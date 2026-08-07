from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image as MPImage
from mediapipe import ImageFormat
import numpy as np
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "face_landmarker.task"

base = python.BaseOptions(model_asset_path=str(MODEL))
opts = vision.FaceLandmarkerOptions(
    base_options=base,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=True,
    num_faces=1,
)
landmarker = vision.FaceLandmarker.create_from_options(opts)

# landmark indices
NOSE_TIP = 1
CHIN = 152
L_EYE = 33
R_EYE = 263
L_MOUTH = 61
R_MOUTH = 291
FOREHEAD = 10


def analyze(path: Path):
    pil = PILImage.open(path).convert("RGB")
    arr = np.asarray(pil)
    mp_image = MPImage(image_format=ImageFormat.SRGB, data=arr)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return {"path": path.name, "faces": 0}
    lm = result.face_landmarks[0]
    nose, chin = lm[NOSE_TIP], lm[CHIN]
    le, re = lm[L_EYE], lm[R_EYE]
    dL = abs(nose.x - le.x)
    dR = abs(re.x - nose.x)
    yaw_ratio = dL / (dR + 1e-9)
    eye_y = (le.y + re.y) / 2
    pitch = (nose.y - eye_y) / (abs(chin.y - eye_y) + 1e-9)
    # interocular distance vs nose-chin (frontal face scale)
    iod = abs(re.x - le.x)
    face_h = abs(chin.y - lm[FOREHEAD].y)
    out = {
        "path": str(path.parent.name),
        "faces": 1,
        "yaw_ratio": round(yaw_ratio, 3),
        "pitch": round(pitch, 3),
        "iod": round(iod, 3),
        "eye_y": round(eye_y, 3),
        "nose_y": round(nose.y, 3),
        "nose_z": round(nose.z, 4),
        "le_z": round(le.z, 4),
        "re_z": round(re.z, 4),
    }
    if result.facial_transformation_matrixes:
        M = np.array(result.facial_transformation_matrixes[0]).reshape(4, 4)
        # rotation approx from matrix
        out["M00"] = round(float(M[0, 0]), 3)
        out["M02"] = round(float(M[0, 2]), 3)
        out["M12"] = round(float(M[1, 2]), 3)
        out["M22"] = round(float(M[2, 2]), 3)
    return out


tests = list((ROOT / "tmp_qc" / "audit").glob("*/before.jpg"))
for p in sorted(tests):
    print(analyze(p))
