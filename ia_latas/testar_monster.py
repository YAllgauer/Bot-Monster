import sys
from pathlib import Path

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "runs/detect/monster_unico/weights/best.pt"
# Imagem pode ser passada na linha de comando: python testar_monster.py foto.jpg
IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else BASE_DIR / "IMG-20260918-WA00021.jpg"

model = YOLO(MODEL_PATH)

results = model.predict(
    source=str(IMAGE_PATH),
    conf=0.5,
    verbose=False
)

confs = [float(b.conf) for r in results for b in r.boxes]

if confs:
    print(f"MONSTER ENCONTRADO (confiança {max(confs):.0%})")
else:
    print("MONSTER NÃO ENCONTRADO")
