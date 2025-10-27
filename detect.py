import os, time, glob, subprocess, tempfile, json, hashlib, sys, traceback, uuid, signal, threading, queue
import numpy as np
import cv2
import boto3
from ultralytics import YOLO
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib

# ================== CONFIG (env sobrescreve) ==================
S3_BUCKET      = os.getenv("S3_BUCKET", "590183969767-detected-images")
S3_PREFIX      = os.getenv("S3_PREFIX", "weapons/")
AWS_REGION     = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
SQS_QUEUE_URL  = os.getenv("SQS_QUEUE_URL", "https://sqs.us-east-1.amazonaws.com/590183969767/detected-images")
SQS_IS_FIFO    = SQS_QUEUE_URL.endswith(".fifo")
SQS_GROUP      = os.getenv("SQS_GROUP", "camera-1")
CAMERA_ID      = os.getenv("CAMERA_ID", "train-camera-01")

ROLL_DIR       = os.getenv("ROLL_DIR", "/var/tmp/roll")   # onde ficam seg-0000000001.ts ...
SAVE_DIR       = os.getenv("SAVE_DIR", "/home/ubuntu/weapon_events")

PRE            = float(os.getenv("CLIP_PRE",  "5"))  # segundos antes
POST           = float(os.getenv("CLIP_POST", "5"))  # segundos depois
CONF           = float(os.getenv("CONF", "0.35"))
IOU            = float(os.getenv("IOU",  "0.45"))
DEVICE         = os.getenv("DEVICE", "cuda")         # "cuda" ou "cpu"
FRAME_STRIDE   = int(os.getenv("FRAME_STRIDE", "2")) # processa 1 a cada N frames

# Classes COCO (default: knife=43, scissors=86). Permite override via CLASSES="43,86"
CLASSES_ENV    = os.getenv("CLASSES", "")
if CLASSES_ENV.strip():
    try:
        CLASSES = [int(x) for x in CLASSES_ENV.split(",") if x.strip()]
    except Exception:
        print("[CFG] CLASSES inválido, usando default [43,86]")
        CLASSES = [43, 86]
else:
    CLASSES = [43, 86]

RTP_PORT       = int(os.getenv("RTP_PORT", "5004"))
PAYLOAD_PT     = int(os.getenv("PAYLOAD_PT", "98"))
CODEC_NAME     = os.getenv("CODEC_NAME", "H265")     # "H265" ou "H264"
LATENCY_MS     = int(os.getenv("LATENCY_MS", "120"))
COOLDOWN       = float(os.getenv("EVENT_COOLDOWN", "8.0"))  # seg entre eventos
MAX_FILES      = int(os.getenv("ROLL_MAX_FILES", "300"))    # p/ splitmuxsink rotation

# ================== AWS ==================
s3  = boto3.client("s3",  region_name=AWS_REGION)
sqs = boto3.client("sqs", region_name=AWS_REGION)

# ================== STATE ==================
Gst.init(None)
stop_flag = threading.Event()
event_q   = queue.Queue(maxsize=64)  # fila p/ processar eventos fora do callback
cnt, t0 = 0, time.time()
last_event_ts = 0.0

def log_err(prefix, e):
    print(prefix, "=>", repr(e))
    traceback.print_exc()

def ensure_dirs():
    for d in (SAVE_DIR, ROLL_DIR, os.path.join(SAVE_DIR, "snapshots"), os.path.join(SAVE_DIR, "clips")):
        os.makedirs(d, exist_ok=True)
    # teste de escrita
    testfile = os.path.join(ROLL_DIR, ".wtest")
    with open(testfile, "w") as f:
        f.write("ok")
    os.remove(testfile)

def pick_segments_by_mtime(center_ts, pre_s=5.0, post_s=5.0):
    """Seleciona .ts cujo mtime cobre [center_ts-pre, center_ts+post]"""
    start, end = center_ts - pre_s, center_ts + post_s
    files = sorted(glob.glob(os.path.join(ROLL_DIR, "seg-*.ts")))
    chosen = []
    for f in files:
        try:
            m = os.path.getmtime(f)
            if (m >= start - 1.0) and (m <= end + 1.0):
                chosen.append((m, f))
        except FileNotFoundError:
            pass
    chosen.sort()
    return [f for _, f in chosen]

def concat_ts_to_mp4(files, out_mp4):
    """Concatena .ts → .mp4 sem re-encode (copy)."""
    if not files:
        print("[CLIP] sem arquivos .ts")
        return False
    with tempfile.NamedTemporaryFile("w", delete=False) as lst:
        for f in files:
            lst.write(f"file '{os.path.abspath(f)}'\n")
        list_path = lst.name
    try:
        cmd = ["ffmpeg","-y","-loglevel","error","-f","concat","-safe","0",
               "-i", list_path, "-c","copy", out_mp4]
        print("[FFMPEG]", " ".join(cmd))
        subprocess.check_call(cmd)
        return True
    except subprocess.CalledProcessError as e:
        log_err("[FFMPEG] erro", e)
        return False
    finally:
        try: os.unlink(list_path)
        except: pass

def upload_and_confirm(local_path, key):
    try:
        print(f"[S3] upload {local_path} -> s3://{S3_BUCKET}/{key}")
        s3.upload_file(local_path, S3_BUCKET, key)
        head = s3.head_object(Bucket=S3_BUCKET, Key=key)
        meta = {
            "s3_uri": f"s3://{S3_BUCKET}/{key}",
            "etag": head.get("ETag","").strip('"'),
            "size": head.get("ContentLength", 0),
            "last_modified": head.get("LastModified").isoformat() if head.get("LastModified") else None,
            "version_id": head.get("VersionId")
        }
        print("[S3] confirmado:", meta)
        return meta
    except Exception as e:
        log_err("[S3] falha", e)
        return None

def send_sqs(payload: dict):
    try:
        body = json.dumps(payload, ensure_ascii=False)
        params = {"QueueUrl": SQS_QUEUE_URL, "MessageBody": body}
        if SQS_IS_FIFO:
            dedup = hashlib.md5(body.encode("utf-8")).hexdigest()
            params.update({"MessageGroupId": SQS_GROUP, "MessageDeduplicationId": dedup})
        resp = sqs.send_message(**params)
        print("[SQS] enviado id:", resp.get("MessageId"))
    except Exception as e:
        log_err("[SQS] falha", e)

# ================== GStreamer pipeline ==================
def build_pipeline():
    if CODEC_NAME.upper() == "H265":
        depay_parse   = "rtph265depay ! h265parse config-interval=1 ! "
        decode_branch = "avdec_h265"
        parse_to_roll = "h265parse"
    else:
        depay_parse   = "rtph264depay ! h264parse config-interval=1 ! "
        decode_branch = "avdec_h264"
        parse_to_roll = "h264parse"
    return (
        f'udpsrc port={RTP_PORT} caps=application/x-rtp,media=video,encoding-name={CODEC_NAME},payload={PAYLOAD_PT},clock-rate=90000 ! '
        f'rtpjitterbuffer latency={LATENCY_MS} drop-on-latency=true do-lost=true ! '
        f'{depay_parse}'
        'tee name=t '
        # Ramo IA
        f't. ! queue leaky=2 max-size-buffers=30 ! {decode_branch} ! videoconvert ! video/x-raw,format=BGR ! '
        'appsink name=aisink emit-signals=true max-buffers=2 drop=true sync=false '
        # Ramo gravação (rolling .ts de 1s)
        f't. ! queue ! {parse_to_roll} ! '
        f'splitmuxsink name=rollsink muxer=mpegtsmux location="{ROLL_DIR}/seg-%010d.ts" max-size-time=1000000000 max-files={MAX_FILES} '
    )

PIPELINE_TXT = build_pipeline()
pipeline     = Gst.parse_launch(PIPELINE_TXT)
aisink       = pipeline.get_by_name("aisink")
if not aisink:
    print("ERRO: não achou appsink 'aisink'. Verifique GStreamer.")
    sys.exit(1)

# ================== YOLO ==================
model = YOLO("yolov8n.pt")
try:
    import torch
    if DEVICE == "cuda" and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        try:
            model.fuse()
        except Exception:
            pass
    elif DEVICE == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() // 2))
except Exception as e:
    log_err("[YOLO/Torch] aviso", e)

# ================== EVENT WORKER ==================
def process_event_worker():
    """Processa eventos sem bloquear o pipeline."""
    while not stop_flag.is_set():
        try:
            evt = event_q.get(timeout=0.3)
        except queue.Empty:
            continue
        try:
            handle_event(evt)
        except Exception as e:
            log_err("[EVENT] falha", e)
        finally:
            event_q.task_done()

def handle_event(evt):
    """
    evt = {
      'ts': float, 'frame': np.array, 'w': int, 'h': int,
      'boxes': [[x1,y1,x2,y2],...], 'confs':[...], 'classes':[...]
    }
    """
    now = evt["ts"]
    frame = evt["frame"]
    w, h = evt["w"], evt["h"]

    print("[ALERTA] Objeto suspeito detectado! Salvando snapshot…")
    snaps_dir = os.path.join(SAVE_DIR, "snapshots")
    snap_name = f"weapon-{int(now)}.jpg"
    snap_path = os.path.join(snaps_dir, snap_name)
    try:
        cv2.imwrite(snap_path, frame)
    except Exception as e:
        log_err("[SNAP] falha", e)

    # Aguardar fechamento de segmentos "depois"
    time.sleep(POST + 0.7)

    segs = pick_segments_by_mtime(now, PRE, POST)
    clips_dir = os.path.join(SAVE_DIR, "clips")
    clip_name = f"weapon-{int(now)}.mp4"
    out_mp4   = os.path.join(clips_dir, clip_name)
    ok = concat_ts_to_mp4(segs, out_mp4)

    # Uploads
    media_sent = []
    key_snap   = f"{S3_PREFIX}snapshots/{snap_name}"
    meta_snap  = upload_and_confirm(snap_path, key_snap)
    if meta_snap:
        media_sent.append(("snapshot", key_snap, meta_snap))

    key_clip, meta_clip = None, None
    if ok:
        key_clip  = f"{S3_PREFIX}clips/{clip_name}"
        meta_clip = upload_and_confirm(out_mp4, key_clip)
        if meta_clip:
            media_sent.append(("clip", key_clip, meta_clip))

    # SQS
    train_id = str(uuid.uuid4())
    base_payload = {
        "event": "weapon_detected",
        "train_id": train_id,
        "camera_id": CAMERA_ID,
        "bucket": S3_BUCKET,
        "ts_epoch": int(now),
        "window": {"pre_s": PRE, "post_s": POST},
        "codec": CODEC_NAME,
        "img_w": w, "img_h": h,
        "classes": evt.get("classes", []),
        "confs": evt.get("confs", []),
        "bboxes": evt.get("boxes", []),  # xyxy
    }
    for kind, s3_key, meta in media_sent:
        payload = dict(base_payload)
        payload.update({
            "kind": kind,
            "s3_key": s3_key,
            "metadata": meta
        })
        send_sqs(payload)

# ================== YOLO LOOP CALLBACK ==================
fps_log_every = 30 * max(1, FRAME_STRIDE)
fps_lock = threading.Lock()

def on_new_sample(sink):
    global cnt, t0, last_event_ts
    sample = sink.emit("pull-sample")
    if sample is None:
        return Gst.FlowReturn.OK

    buf  = sample.get_buffer()
    caps = sample.get_caps().get_structure(0)
    w, h = caps.get_value('width'), caps.get_value('height')
    ok, mapinfo = buf.map(Gst.MapFlags.READ)
    if not ok:
        return Gst.FlowReturn.OK
    try:
        # BGR (appsink) → frame
        frame = np.frombuffer(mapinfo.data, dtype=np.uint8).reshape((h, w, 3)).copy()
    finally:
        buf.unmap(mapinfo)

    cnt += 1
    if FRAME_STRIDE > 1 and (cnt % FRAME_STRIDE) != 0:
        return Gst.FlowReturn.OK

    # YOLO
    res = model.predict(
        frame, imgsz=640, conf=CONF, iou=IOU, classes=CLASSES,
        device=DEVICE, verbose=False
    )[0]

    num = 0
    boxes_l, confs_l, classes_l = [], [], []
    if res.boxes is not None and len(res.boxes) > 0:
        num = len(res.boxes)
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls  = res.boxes.cls.cpu().numpy().astype(int)
        boxes_l = xyxy.tolist()
        confs_l = conf.tolist()
        classes_l = cls.tolist()

    # logging de FPS/contagem
    if cnt % fps_log_every == 0:
        with fps_lock:
            fps = cnt / (time.time() - t0 + 1e-6)
        print(f"[YOLO] frames={cnt} fps~{fps:.1f} objetos={num}")

    # evento (cooldown)
    now = time.time()
    if num > 0 and (now - last_event_ts) >= COOLDOWN:
        last_event_ts = now
        evt = {
            "ts": now,
            "frame": frame,
            "w": int(w), "h": int(h),
            "boxes": boxes_l,
            "confs": confs_l,
            "classes": classes_l
        }
        try:
            event_q.put_nowait(evt)
        except queue.Full:
            print("[EVENT] fila cheia, descartando evento…")

    return Gst.FlowReturn.OK

aisink.connect("new-sample", on_new_sample)

# ================== SIGNALS & MAIN ==================
def handle_sigterm(signum, frame):
    print(f"[SIG] recebido {signum}, finalizando…")
    stop_flag.set()

signal.signal(signal.SIGINT, handle_sigterm)
signal.signal(signal.SIGTERM, handle_sigterm)

def main():
    try:
        ensure_dirs()
    except Exception as e:
        log_err("[DIR] erro ao preparar diretórios", e); sys.exit(1)

    # Worker de eventos
    worker = threading.Thread(target=process_event_worker, daemon=True)
    worker.start()

    # Pipeline
    pipeline.set_state(Gst.State.PLAYING)
    print(f"[GST] pipeline PLAYING (RTP {CODEC_NAME} porta {RTP_PORT}, PT={PAYLOAD_PT})")
    print("[GST] rtpjitterbuffer: drop-on-latency=TRUE do-lost=TRUE | appsink: sync=FALSE drop=TRUE")
    print(f"[CFG] CLASSES = {CLASSES}")

    bus = pipeline.get_bus()
    try:
        while not stop_flag.is_set():
            msg = bus.timed_pop_filtered(
                100 * Gst.MSECOND,
                Gst.MessageType.ERROR | Gst.MessageType.EOS
            )
            if msg and msg.type == Gst.MessageType.ERROR:
                err, dbg = msg.parse_error()
                print("[GST][ERR]", err, dbg)
                break
            if msg and msg.type == Gst.MessageType.EOS:
                print("[GST] EOS")
                break
    finally:
        print("[GST] parando pipeline…")
        pipeline.set_state(Gst.State.NULL)
        stop_flag.set()
        try:
            event_q.join()
        except Exception:
            pass
        print("[GST] stopped")

if __name__ == "__main__":
    main()
