import cv2
import numpy as np
import imutils
from ultralytics import YOLO
import cvzone
import time

# ================== CONFIG ==================
MODEL_PATH = "best.pt"     # Your model file
MANGO_LABEL = "mangooo"    # Mango class name used during training
SPOT_LABEL  = "black_spot" # Black spot class name used during training
THRESH_FAIL = 0.70         # > 80% = FAIL, < 80% = PASS
PRED_CONF   = 0.25         # Minimum confidence for display/calculation
# ============================================

def intersection_area(boxA, boxB):
    # box = (x1, y1, x2, y2)
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    if xB <= xA or yB <= yA:
        return 0.0
    return float((xB - xA) * (yB - yA))

def mask_from_box(shape_hw, box):
    # Create a binary mask from bbox
    h, w = shape_hw
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = np.clip(x1, 0, w-1); x2 = np.clip(x2, 0, w-1)
    y1 = np.clip(y1, 0, h-1); y2 = np.clip(y2, 0, h-1)
    mask = np.zeros((h, w), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return mask

def combine_masks(masks):
    """ Merge multiple masks into one (logical OR) """
    if len(masks) == 0:
        return None
    acc = masks[0].copy()
    for m in masks[1:]:
        acc = np.logical_or(acc, m)
    return acc

def to_np_mask(ultra_mask, H, W):
    """
    Convert ultralytics mask (tensor [H',W'] scaled) to numpy bool mask [H,W]
    r.masks.data[i] is a 2D tensor (after internal resize)
    You can also use .masks[i].data.cpu().numpy(), but here we rely on r.masks.data
    """
    m = ultra_mask.astype(np.uint8)
    # Some models already match the image size; if not, resize
    if m.shape[0] != H or m.shape[1] != W:
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    return m.astype(bool)

def main():
    model = YOLO(MODEL_PATH)
    names = model.names  # dict: id->name
    # Find indices of target classes
    mango_ids = [i for i, n in names.items() if n == MANGO_LABEL]
    spot_ids  = [i for i, n in names.items() if n == SPOT_LABEL]

    if len(mango_ids) == 0 or len(spot_ids) == 0:
        raise ValueError(f"Classes not found in model: MANGO='{MANGO_LABEL}'({mango_ids}), SPOT='{SPOT_LABEL}'({spot_ids})\n"
                         f"Check class names with print(model.names) first")

    mango_id = mango_ids[0]
    spot_id  = spot_ids[0]

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError("Failed to open camera")

    prev_t = time.time()

    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("Failed to read image from camera")
                break

            frame = imutils.resize(frame, width=1080)
            H, W = frame.shape[:2]

            # Prediction
            results = model.predict(frame, conf=PRED_CONF, verbose=False)
            r = results[0]

            # Extract boxes and masks (if available)
            has_masks = (r.masks is not None) and (getattr(r.masks, 'data', None) is not None)
            boxes = r.boxes
            mango_items = []
            spot_items = []

            if boxes is not None and len(boxes) > 0:
                for idx, box in enumerate(boxes):
                    cls_id = int(box.cls[0])
                    conf   = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    label = names.get(cls_id, str(cls_id))

                    # Prepare “mask of this object” if segmentation exists
                    obj_mask = None
                    if has_masks and idx < len(r.masks.data):
                        # r.masks.data: tensor (N, Hm, Wm) -> numpy bool mask (H,W)
                        m = r.masks.data[idx].cpu().numpy()
                        obj_mask = to_np_mask(m, H, W)

                    item = {
                        "cls_id": cls_id,
                        "label": label,
                        "conf": conf,
                        "box": (x1, y1, x2, y2),
                        "mask": obj_mask
                    }
                    if cls_id == mango_id:
                        mango_items.append(item)
                    elif cls_id == spot_id:
                        spot_items.append(item)

            # Draw results + calculate ratio of black spots to mango area
            for m_idx, m in enumerate(mango_items, start=1):
                x1, y1, x2, y2 = m["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cvzone.putTextRect(frame, f'{MANGO_LABEL} {m["conf"]*100:.1f}%', (x1, max(20, y1-10)),
                                   colorT=(0,0,0), colorB=(255,255,255), colorR=(255,255,255),
                                   scale=0.9, thickness=2, border=2, font=cv2.FONT_HERSHEY_SIMPLEX)

                # Create mask for this mango
                if m["mask"] is not None:
                    mango_mask = m["mask"]
                else:
                    # Fallback: use bbox as rough mask
                    mango_mask = mask_from_box((H, W), m["box"]).astype(bool)

                mango_area = float(np.count_nonzero(mango_mask))
                if mango_area <= 0:
                    continue

                # Collect masks of black spots overlapping this mango
                spot_masks_in_mango = []
                for s in spot_items:
                    # Rough filter by checking bbox overlap first
                    interA = intersection_area(m["box"], s["box"])
                    if interA <= 0:
                        continue

                    if s["mask"] is not None:
                        spot_mask = s["mask"]
                    else:
                        spot_mask = mask_from_box((H, W), s["box"]).astype(bool)

                    # Keep only the part overlapping with mango
                    spot_on_mango = np.logical_and(spot_mask, mango_mask)
                    if np.any(spot_on_mango):
                        spot_masks_in_mango.append(spot_on_mango)

                # Merge all black spots on this mango into one mask
                if len(spot_masks_in_mango) > 0:
                    union_spots = combine_masks(spot_masks_in_mango)
                    spot_area_on_mango = float(np.count_nonzero(union_spots))
                else:
                    spot_area_on_mango = 0.0

                ratio = spot_area_on_mango / mango_area  # 0..1
                percent = ratio * 100.0

                # Display ratio and PASS/FAIL result
                cx = x1 + 10
                cy = y1 + 25
                cvzone.putTextRect(frame, f'Black spots: {percent:.1f} %', (x1, y2 + 10),
                                   colorT=(0,0,0), colorB=(255,255,255), colorR=(255,255,255),
                                   scale=0.9, thickness=2, border=2, font=cv2.FONT_HERSHEY_SIMPLEX)

                if ratio > THRESH_FAIL:
                    cvzone.putTextRect(frame, 'FAIL', (x1, y1 - 45),
                                       colorT=(255,255,255), colorB=(0,0,255), colorR=(0,0,255),
                                       scale=1.2, thickness=2, border=2, font=cv2.FONT_HERSHEY_SIMPLEX)
                else:
                    cvzone.putTextRect(frame, 'PASS', (x1, y1 - 45),
                                       colorT=(0,0,0), colorB=(0,255,0), colorR=(0,255,0),
                                       scale=1.2, thickness=2, border=2, font=cv2.FONT_HERSHEY_SIMPLEX)

            # Display FPS
            now = time.time()
            fps = 1.0 / (now - prev_t) if now > prev_t else 0
            prev_t = now
            cvzone.putTextRect(frame, f'FPS: {fps:.1f}', (20, 20),
                               colorT=(0,0,0), colorB=(255,255,255), colorR=(255,255,255),
                               scale=0.8, thickness=2, border=2, font=cv2.FONT_HERSHEY_SIMPLEX)

            cv2.imshow("Mango Quality Checker", frame)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break

    except KeyboardInterrupt:
        print("KeyboardInterrupt -> EXIT")
    finally:
        cam.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
