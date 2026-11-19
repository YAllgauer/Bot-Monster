import shutil
import zipfile
from pathlib import Path

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

# Arquivo ZIP do dataset
ZIP_PATH = BASE_DIR / "monster_energy.v1i.yolov8.zip"
DATASET_DIR = BASE_DIR / "dataset_monster"

# Classe do dataset original que NAO e lata de Monster (fotos de "monstros" de verdade).
# Essas caixas sao removidas e as imagens viram exemplos negativos (fundo).
CLASSE_NONE = 7

# Extrai o dataset do zero
if DATASET_DIR.exists():
    shutil.rmtree(DATASET_DIR)
DATASET_DIR.mkdir()

with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
    zip_ref.extractall(DATASET_DIR)

# Converte os 15 sabores em uma classe unica "monster" (id 0)
for label_file in DATASET_DIR.rglob("labels/*.txt"):
    novas_linhas = []
    for linha in label_file.read_text().splitlines():
        partes = linha.split()
        if not partes or int(partes[0]) == CLASSE_NONE:
            continue
        novas_linhas.append(" ".join(["0"] + partes[1:]))
    label_file.write_text("\n".join(novas_linhas) + ("\n" if novas_linhas else ""))

# data.yaml com caminhos absolutos e uma unica classe
DATA_YAML = DATASET_DIR / "data.yaml"
DATA_YAML.write_text(
    f"path: '{DATASET_DIR.as_posix()}'\n"
    "train: train/images\n"
    "val: valid/images\n"
    "test: test/images\n"
    "nc: 1\n"
    "names: ['monster']\n"
)

# Modelo YOLO inicial
model = YOLO("yolov8n.pt")

# Treinamento
model.train(
    data=str(DATA_YAML),
    epochs=100,
    imgsz=640,
    batch=16,
    project=str(BASE_DIR / "runs" / "detect"),
    name="monster_unico",
    exist_ok=True,
)

print("Treinamento concluído!")
print("Pesos: runs/detect/monster_unico/weights/best.pt")
