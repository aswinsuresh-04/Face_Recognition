import cv2
import numpy as np
import mediapipe as mp
import face_recognition
import time
import os
import threading
from queue import Queue
from glob import glob
import json
import tkinter as tk
from tkinter import simpledialog

# ========= Settings =========
MAX_FACES = 2
DRAW_LANDMARKS = True

THUMB_SIZE = 120
OVERLAY_ALPHA = 0.1
RECOG_INTERVAL = 5
FACE_RESIZE = 200
DIST_THRESH = 0.45
CAPTURE_TIME = 6.0
SNAPSHOT_EVERY = 0.4
MIN_SNAPSHOTS = 6
MAX_RECENT_SNAPSHOTS = 10

FACES_DIR = "faces"
os.makedirs(FACES_DIR, exist_ok=True)

# ========= MediaPipe =========
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# ========= Database =========
KNOWN_ENCODINGS = {}  # name -> list of encodings
KNOWN_IMAGES = {}     # name -> thumbnail
KNOWN_METADATA = {}   # name -> metadata dict

def _is_image(p): return p.lower().endswith((".jpg", ".jpeg", ".png"))

def load_database():
    KNOWN_ENCODINGS.clear()
    KNOWN_IMAGES.clear()
    KNOWN_METADATA.clear()

    # Subfolders
    for entry in os.listdir(FACES_DIR):
        sub = os.path.join(FACES_DIR, entry)
        if os.path.isdir(sub):
            enc_list = []
            imgs = sorted([p for p in glob(os.path.join(sub, "*")) if _is_image(p)])
            thumb_set = False
            for ip in imgs:
                img = face_recognition.load_image_file(ip)
                encs = face_recognition.face_encodings(img, num_jitters=1)
                if len(encs):
                    enc_list.append(encs[0])
                    if not thumb_set:
                        KNOWN_IMAGES[entry] = cv2.imread(ip)
                        thumb_set = True
            if enc_list:
                KNOWN_ENCODINGS[entry] = enc_list
            # Load metadata if exists
            meta_file = os.path.join(sub, "info.json")
            if os.path.exists(meta_file):
                with open(meta_file, "r") as f:
                    KNOWN_METADATA[entry] = json.load(f)

    # Root images
    root_imgs = [p for p in glob(os.path.join(FACES_DIR, "*")) if _is_image(p)]
    for ip in root_imgs:
        name = os.path.splitext(os.path.basename(ip))[0]
        if name in KNOWN_ENCODINGS: continue
        img = face_recognition.load_image_file(ip)
        encs = face_recognition.face_encodings(img, num_jitters=1)
        if len(encs):
            KNOWN_ENCODINGS[name] = [encs[0]]
            KNOWN_IMAGES[name] = cv2.imread(ip)

load_database()
print(f"[INFO] Loaded {sum(len(v) for v in KNOWN_ENCODINGS.values())} encodings across {len(KNOWN_ENCODINGS)} people.")

# ========= FPS =========
class FPS:
    def __init__(self):
        self.t0 = time.time()
        self.acc = 0.0
        self.n = 0
    def tick(self):
        t = time.time()
        dt = t - self.t0
        self.t0 = t
        self.acc += (1.0 / dt) if dt > 0 else 0.0
        self.n += 1
    def value(self):
        return self.acc / max(1, self.n)

# ========= Helpers =========
def draw_bbox_from_landmarks(image, landmarks, color=(0, 255, 0), thickness=2):
    h, w, _ = image.shape
    xs = [int(l.x * w) for l in landmarks]
    ys = [int(l.y * h) for l in landmarks]
    x1, y1 = max(min(xs), 0), max(min(ys), 0)
    x2, y2 = min(max(xs), w-1), min(max(ys), h-1)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    return (x1, y1, x2, y2)

# Global for thumbnail click detection
THUMB_POSITIONS = []

def overlay_thumbnail_stack(frame, thumbs):
    global THUMB_POSITIONS
    THUMB_POSITIONS.clear()
    if not thumbs: return
    h, w, _ = frame.shape
    margin = 10
    y = h - margin
    for thumb_img in thumbs[::-1]:
        if thumb_img is None: continue
        thumb = cv2.resize(thumb_img, (THUMB_SIZE, THUMB_SIZE))
        y = y - THUMB_SIZE
        x = w - THUMB_SIZE - margin
        frame[y:y+THUMB_SIZE, x:x+THUMB_SIZE] = thumb
        # store position for click
        THUMB_POSITIONS.append((x, y, x+THUMB_SIZE, y+THUMB_SIZE, thumb_img))
        y = y - margin

def check_thumbnail_click(mx, my):
    for (x1, y1, x2, y2, img) in THUMB_POSITIONS:
        if x1 <= mx <= x2 and y1 <= my <= y2:
            return img
    return None

def encode_face_fast(face_bgr):
    if face_bgr.size == 0: return None
    try:
        face_bgr = cv2.resize(face_bgr, (FACE_RESIZE, FACE_RESIZE))
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        encs = face_recognition.face_encodings(rgb, num_jitters=1)
        return encs[0] if len(encs) else None
    except Exception:
        return None

def match_known(enc):
    if enc is None or not KNOWN_ENCODINGS: return None, None
    best_name, best_dist, best_thumb = None, float("inf"), None
    for name, enc_list in KNOWN_ENCODINGS.items():
        dists = face_recognition.face_distance(enc_list, enc)
        idx = int(np.argmin(dists))
        if dists[idx] < DIST_THRESH and dists[idx] < best_dist:
            best_dist = dists[idx]
            best_name = name
            best_thumb = KNOWN_IMAGES.get(name, None)
    return best_name, best_thumb

# ========= Name/Metadata prompt =========
def _tk_metadata_prompt(result_queue):
    root = tk.Tk()
    root.withdraw()
    try:
        name = simpledialog.askstring("New Face Detected", "Enter Name:")
        age = simpledialog.askstring("Age", "Enter Age:")
        address = simpledialog.askstring("Address", "Enter Address:")
        phone = simpledialog.askstring("Phone", "Enter Phone Number:")
    except:
        name, age, address, phone = "", "", "", ""
    finally:
        result_queue.put((name.strip(), age.strip(), address.strip(), phone.strip()))
        try: root.destroy()
        except: pass

class MetadataPromptManager:
    def __init__(self):
        self.active = False
        self.result_queue = Queue()
        self.pending_snaps = None
        self.pending_encs = None
    def launch(self, snapshots, encs):
        if self.active: return
        self.active = True
        self.pending_snaps = [s.copy() for s in snapshots]
        self.pending_encs = [e.copy() for e in encs]
        t = threading.Thread(target=_tk_metadata_prompt, args=(self.result_queue,), daemon=True)
        t.start()
    def poll(self):
        if not self.active or self.result_queue.empty(): return None
        name, age, address, phone = self.result_queue.get()
        self.active = False
        snaps, encs = self.pending_snaps, self.pending_encs
        self.pending_snaps, self.pending_encs = None, None
        return (name, age, address, phone, snaps, encs)

prompt_mgr = MetadataPromptManager()

def add_new_person(name, age, address, phone, snapshots, encs):
    if not name or not snapshots or not encs: return False
    person_dir = os.path.join(FACES_DIR, name)
    os.makedirs(person_dir, exist_ok=True)
    ts = int(time.time())
    for i, img in enumerate(snapshots):
        cv2.imwrite(os.path.join(person_dir, f"{ts}_{i}.jpg"), img)
    KNOWN_ENCODINGS[name] = encs
    KNOWN_IMAGES[name] = snapshots[len(snapshots)//2]
    KNOWN_METADATA[name] = {"age": age, "address": address, "phone": phone}
    with open(os.path.join(person_dir,"info.json"), "w") as f:
        json.dump(KNOWN_METADATA[name], f)
    print(f"[INFO] Added {name}: {len(encs)} encodings, {len(snapshots)} snapshots.")
    return True

def make_slot_state():
    return {
        "last_name": None,
        "last_thumb": None,
        "last_seen": 0.0,
        "capturing": False,
        "capture_start": 0.0,
        "last_snap_time": 0.0,
        "snapshots": [],
        "encs": [],
        "prompted": False,
    }

# Mouse callback
def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        img = check_thumbnail_click(x, y)
        if img is not None:
            # show full-size with metadata
            name_found = None
            for n, t in KNOWN_IMAGES.items():
                if np.array_equal(t, img):
                    name_found = n
                    break
            if name_found:
                meta = KNOWN_METADATA.get(name_found, {})
                display_text = f"Name: {name_found}, Age: {meta.get('age','')}, Address: {meta.get('address','')}, Phone: {meta.get('phone','')}"
                cv2.imshow(display_text, img)
                cv2.waitKey(0)
                cv2.destroyWindow(display_text)

# ========= Main =========
def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[ERROR] Could not open camera.")
        return

    fps = FPS()
    frame_count = 0
    slots = [make_slot_state() for _ in range(MAX_FACES)]

    cv2.namedWindow("Face App — Multi-Angle Capture")
    cv2.setMouseCallback("Face App — Multi-Angle Capture", on_mouse)

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=MAX_FACES,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        print("[INFO] Camera started. Press 'q' to quit. Press 'v' to view captured faces.")

        while True:
            ok, frame = cap.read()
            if not ok: break

            now = time.time()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = face_mesh.process(rgb)
            rgb.flags.writeable = True

            fps.tick()
            frame_count += 1
            overlay = frame.copy()
            faces_found = 0
            thumbs_for_stack = []

            # handle metadata prompt
            res = prompt_mgr.poll()
            if res is not None:
                name, age, address, phone, snaps, encs = res
                if name:
                    add_new_person(name, age, address, phone, snaps, encs)
                for s in slots:
                    s["capturing"] = False
                    s["prompted"] = False
                    s["snapshots"].clear()
                    s["encs"].clear()
                    s["capture_start"] = 0.0
                    s["last_snap_time"] = 0.0
                    s["last_name"] = name if name else s["last_name"]
                    if name and name in KNOWN_IMAGES:
                        s["last_thumb"] = KNOWN_IMAGES[name]

            if results.multi_face_landmarks:
                for i, face_landmarks in enumerate(results.multi_face_landmarks[:MAX_FACES]):
                    faces_found += 1
                    bbox = draw_bbox_from_landmarks(frame, face_landmarks.landmark)
                    x1, y1, x2, y2 = bbox
                    face_bgr = frame[y1:y2, x1:x2]
                    slot = slots[i]
                    slot["last_seen"] = now
                    name_to_show = slot["last_name"] if slot["last_name"] else "Detecting..."

                    if DRAW_LANDMARKS:
                        light_blue = (173,216,230)
                        mp_drawing.draw_landmarks(
                            overlay, face_landmarks, mp_face_mesh.FACEMESH_TESSELATION,
                            mp_drawing.DrawingSpec(color=light_blue, thickness=1, circle_radius=1),
                            mp_drawing.DrawingSpec(color=light_blue, thickness=1)
                        )
                        mp_drawing.draw_landmarks(
                            overlay, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style()
                        )

                    if frame_count % RECOG_INTERVAL == 0 and face_bgr.size > 0:
                        enc = encode_face_fast(face_bgr)
                        match_name, match_thumb = match_known(enc)
                        if match_name:
                            slot["last_name"] = match_name
                            slot["last_thumb"] = match_thumb
                            slot["capturing"] = False
                            slot["prompted"] = False
                            slot["snapshots"].clear()
                            slot["encs"].clear()
                            name_to_show = match_name
                        else:
                            if not slot["capturing"]:
                                slot["capturing"] = True
                                slot["capture_start"] = now
                                slot["last_snap_time"] = 0.0
                                slot["snapshots"].clear()
                                slot["encs"].clear()
                                slot["prompted"] = False
                            if enc is not None and (now - slot["last_snap_time"] >= SNAPSHOT_EVERY):
                                slot["snapshots"].append(face_bgr.copy())
                                slot["encs"].append(enc)
                                slot["last_snap_time"] = now
                            elapsed = now - slot["capture_start"]
                            if elapsed < CAPTURE_TIME:
                                name_to_show = f"Capturing… {elapsed:.1f}/{CAPTURE_TIME:.0f}s"
                            elif not slot["prompted"] and not prompt_mgr.active:
                                if len(slot["snapshots"]) >= MIN_SNAPSHOTS:
                                    prompt_mgr.launch(slot["snapshots"], slot["encs"])
                                    slot["prompted"] = True
                                    name_to_show = "Awaiting name…"
                            slot["last_name"] = name_to_show

                    cv2.putText(frame, name_to_show, (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0),2)
                    if slot["last_thumb"] is not None and "Capturing" not in name_to_show and "Awaiting" not in name_to_show:
                        thumbs_for_stack.append(slot["last_thumb"])

            cv2.addWeighted(overlay, OVERLAY_ALPHA, frame, 1-OVERLAY_ALPHA,0,frame)
            cv2.putText(frame, f"Faces: {faces_found}", (10,28),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,0),2)
            cv2.putText(frame, "Press Q to quit, V to view gallery", (10,75),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),1)
            fps_text = f"FPS: {fps.value():.1f}"
            (tw,th),_ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX,0.6,2)
            cv2.putText(frame, fps_text,(frame.shape[1]-tw-10,25),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)

            # Thumbnail stack bottom-right
            overlay_thumbnail_stack(frame, thumbs_for_stack)

            cv2.imshow("Face App — Multi-Angle Capture", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('v'):
                # show gallery of all faces
                for name, img in KNOWN_IMAGES.items():
                    meta = KNOWN_METADATA.get(name,{})
                    text = f"Name: {name}, Age: {meta.get('age','')}, Address: {meta.get('address','')}, Phone: {meta.get('phone','')}"
                    cv2.imshow(text, img)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
