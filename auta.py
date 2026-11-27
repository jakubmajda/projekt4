from __future__ import annotations

import importlib
import struct
import subprocess
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple


OPENVINO_NIGHTLY_INDEX = (
    "https://storage.openvinotoolkit.org/simple/wheels/nightly"
)


def ensure_dependencies() -> None:
    if sys.version_info[:2] != (3, 15):
        raise RuntimeError(
            "Ten projekt jest przygotowany dla Python 3.15.\n"
            f"Uruchom go interpreterem Python 3.15; wykryto: {sys.version.split()[0]}."
        )

    if struct.calcsize("P") * 8 != 64:
        raise RuntimeError(
            "Wymagana jest 64-bitowa wersja Pythona 3.15."
        )

    print("Sprawdzanie wymaganych bibliotek (Python 3.15)...")
    modules_to_packages = {
        "numpy": "numpy",
        "cv2": "opencv-python",
        "openvino": "openvino",
    }

    missing = []
    for module_name, package_name in modules_to_packages.items():
        try:
            importlib.import_module(module_name)
        except Exception:
            missing.append((module_name, package_name))

    if not missing:
        print("Wszystkie wymagane biblioteki są już zainstalowane.\n")
        return

    print("Brakujące biblioteki:")
    for module_name, package_name in missing:
        print(f"  - {package_name}")
    print("\nAutomatyczna instalacja. Nie zamykaj okna CMD...\n")


    pip_command = [sys.executable, "-m", "pip"]
    try:
        subprocess.run(
            pip_command + ["--version"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        try:
            import ensurepip
            ensurepip.bootstrap()
        except Exception as exc:
            raise RuntimeError(
                "Nie można uruchomić pip ani modułu ensurepip. "
                "Zainstaluj pełną dystrybucję Python 3.15.\n"
                f"Szczegóły: {exc}"
            ) from exc

    def run_pip(arguments: List[str]) -> None:
        command = pip_command + arguments
        print("Uruchamiam: " + " ".join(command[2:]))
        subprocess.run(command, check=True)

    try:
        run_pip(["install", "--upgrade", "pip"])

        missing_modules = {module for module, _package in missing}
        if "numpy" in missing_modules or "cv2" in missing_modules:
            run_pip(["install", "--upgrade", "numpy", "opencv-python"])

        if "openvino" in missing_modules:

            run_pip([
                "install", "--pre", "--upgrade", "openvino",
                "--extra-index-url", OPENVINO_NIGHTLY_INDEX,
            ])

    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Automatyczna instalacja bibliotek nie powiodła się.\n"
            "Sprawdź połączenie z Internetem i upewnij się, że zapora "
            "nie blokuje połączeń z PyPI oraz serwerem OpenVINO.\n"
            f"Kod zakończenia instalatora: {exc.returncode}"
        ) from exc

    importlib.invalidate_caches()
    try:
        for module_name in modules_to_packages:
            importlib.import_module(module_name)
    except Exception as exc:
        raise RuntimeError(
            "Biblioteki zostały pobrane, ale nie można ich zaimportować.\n"
            "Na Windows może być wymagany Microsoft Visual C++ Redistributable "
            "2015–2022 (x64).\n"
            f"Szczegóły: {exc}"
        ) from exc

    print("\nInstalacja bibliotek zakończona pomyślnie.\n")



try:
    ensure_dependencies()
except Exception as exc:
    print(f"\nBŁĄD PRZYGOTOWANIA ŚRODOWISKA: {exc}")
    input("\nNaciśnij Enter, aby zamknąć okno...")
    sys.exit(1)

import cv2
import numpy as np
import openvino as ov



DETECTOR_NAME = "vehicle-detection-0200"
CLASSIFIER_NAME = "vehicle-attributes-recognition-barrier-0042"

MODEL_ZOO_BASE_URL = (
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/temp"
)
DETECTOR_BASE_URL = f"{MODEL_ZOO_BASE_URL}/{DETECTOR_NAME}/FP32"
CLASSIFIER_BASE_URL = f"{MODEL_ZOO_BASE_URL}/{CLASSIFIER_NAME}/FP16"


VEHICLE_TYPES = [
    "Samochód osobowy",
    "Samochód dostawczy",
    "Samochód ciężarowy",
    "Autobus",
]


DETECTION_THRESHOLD = 0.60


class ProgramError(Exception):
    pass


def _is_valid_model_file(path: Path, minimum_size: int) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < minimum_size:
            return False
        if path.suffix.lower() == ".xml":
            root = ET.parse(path).getroot()
            if root.tag != "net":
                return False
        return True
    except (OSError, ET.ParseError):
        return False


def download_file(url: str, destination: Path, minimum_size: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _is_valid_model_file(destination, minimum_size):
        print(f"Model już pobrany: {destination.name}")
        return


    destination.unlink(missing_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.unlink(missing_ok=True)
    print(f"Pobieranie: {destination.name}")

    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "VehicleTypeRecognition/1.0"},
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            with temporary.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)

        if not _is_valid_model_file(temporary, minimum_size):
            raise ProgramError(
                f"Pobrany plik {destination.name} jest niekompletny lub uszkodzony. "
                "Usuń go i spróbuj ponownie."
            )
        temporary.replace(destination)
    except ProgramError:
        temporary.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        temporary.unlink(missing_ok=True)
        raise ProgramError(
            f"Nie udało się pobrać modelu {destination.name}.\n"
            "Sprawdź połączenie z Internetem i spróbuj ponownie.\n"
            f"Szczegóły: {exc}"
        ) from exc


def ensure_models(models_dir: Path) -> Tuple[Path, Path]:
    detector_xml = models_dir / f"{DETECTOR_NAME}.xml"
    detector_bin = models_dir / f"{DETECTOR_NAME}.bin"
    classifier_xml = models_dir / f"{CLASSIFIER_NAME}.xml"
    classifier_bin = models_dir / f"{CLASSIFIER_NAME}.bin"



    files = [
        (f"{DETECTOR_BASE_URL}/{DETECTOR_NAME}.xml", detector_xml, 80_000),
        (f"{DETECTOR_BASE_URL}/{DETECTOR_NAME}.bin", detector_bin, 1_000_000),
        (f"{CLASSIFIER_BASE_URL}/{CLASSIFIER_NAME}.xml", classifier_xml, 80_000),
        (f"{CLASSIFIER_BASE_URL}/{CLASSIFIER_NAME}.bin", classifier_bin, 1_000_000),
    ]
    for url, path, minimum_size in files:
        download_file(url, path, minimum_size)

    return detector_xml, classifier_xml


def load_models(detector_xml: Path, classifier_xml: Path):
    print("Wczytywanie modeli AI (CPU)...")
    core = ov.Core()
    try:
        detector = core.compile_model(core.read_model(str(detector_xml)), "CPU")
        classifier = core.compile_model(core.read_model(str(classifier_xml)), "CPU")
    except Exception as exc:
        raise ProgramError(f"Nie udało się uruchomić modeli OpenVINO: {exc}") from exc

    return detector, classifier


def prepare_blob(image: np.ndarray, input_shape: Tuple[int, ...]) -> np.ndarray:
    if len(input_shape) != 4:
        raise ProgramError(f"Nieobsługiwany kształt wejścia modelu: {input_shape}")
    height, width = int(input_shape[2]), int(input_shape[3])
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    blob = resized.transpose(2, 0, 1)[np.newaxis, ...]
    return np.ascontiguousarray(blob, dtype=np.float32)


def detect_vehicles(
    detector,
    image: np.ndarray,
    confidence_threshold: float = DETECTION_THRESHOLD,
) -> List[Tuple[int, int, int, int, float]]:
    height, width = image.shape[:2]
    blob = prepare_blob(image, tuple(detector.input(0).shape))
    inference = detector([blob])
    detections = np.asarray(inference[detector.output(0)]).reshape(-1, 7)

    found: List[Tuple[int, int, int, int, float]] = []
    for row in detections:

        _image_id, class_id, confidence, x_min, y_min, x_max, y_max = row.tolist()
        if confidence < confidence_threshold or int(class_id) != 0:
            continue

        x1 = max(0, min(width - 1, int(round(x_min * width))))
        y1 = max(0, min(height - 1, int(round(y_min * height))))
        x2 = max(0, min(width, int(round(x_max * width))))
        y2 = max(0, min(height, int(round(y_max * height))))
        if x2 <= x1 or y2 <= y1:
            continue


        pad_x = int((x2 - x1) * 0.04)
        pad_y = int((y2 - y1) * 0.04)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(width, x2 + pad_x)
        y2 = min(height, y2 + pad_y)

        found.append((x1, y1, x2, y2, float(confidence)))


    found.sort(key=lambda box: (box[1], box[0]))
    return found


def _softmax(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64)
    values = values - np.max(values)
    exp_values = np.exp(values)
    return exp_values / np.sum(exp_values)


def _as_probabilities(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ProgramError("Model klasyfikujący zwrócił nieprawidłowy wynik.")

    total = float(np.sum(values))
    if np.all(values >= 0.0) and np.all(values <= 1.0) and 0.90 <= total <= 1.10:
        return values / total
    return _softmax(values)


def classify_vehicle(classifier, vehicle_crop: np.ndarray) -> Tuple[str, float]:
    blob = prepare_blob(vehicle_crop, tuple(classifier.input(0).shape))
    inference = classifier([blob])



    type_scores = None
    for output_port in classifier.outputs:
        values = np.asarray(inference[output_port]).reshape(-1)
        if values.size == len(VEHICLE_TYPES):
            type_scores = values
            break

    if type_scores is None:
        raise ProgramError(
            "Nie udało się znaleźć wyjścia klasyfikatora zawierającego 4 typy pojazdów."
        )

    probabilities = _as_probabilities(type_scores)
    best_index = int(np.argmax(probabilities))
    return VEHICLE_TYPES[best_index], float(probabilities[best_index])


def read_image_compat(image_path: Path) -> np.ndarray | None:
    try:
        encoded = np.fromfile(str(image_path), dtype=np.uint8)
    except OSError:
        return None
    if encoded.size == 0:
        return None
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def write_image_compat(image_path: Path, image: np.ndarray) -> bool:
    try:
        success, encoded = cv2.imencode(image_path.suffix or ".jpg", image)
        if not success:
            return False
        encoded.tofile(str(image_path))
        return image_path.is_file() and image_path.stat().st_size > 0
    except OSError:
        return False


def process_image(
    image_path: Path,
    detector,
    classifier,
    output_dir: Path,
) -> Path:
    image = read_image_compat(image_path)
    if image is None:
        raise ProgramError(
            f"Nie można otworzyć obrazu: {image_path}\n"
            "Sprawdź ścieżkę i upewnij się, że plik jest obrazem JPG, PNG lub BMP."
        )

    boxes = detect_vehicles(detector, image)
    print(f"\nWykryto pojazdów: {len(boxes)}")
    annotated = image.copy()

    if not boxes:
        print("Nie wykryto pojazdów na zdjęciu.")

    for index, (x1, y1, x2, y2, detection_confidence) in enumerate(boxes, start=1):
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        vehicle_type, type_confidence = classify_vehicle(classifier, crop)
        print(
            f"{index}. {vehicle_type} | "
            f"pewność klasyfikacji: {type_confidence * 100:.1f}% | "
            f"pewność detekcji: {detection_confidence * 100:.1f}%"
        )

        label = f"{vehicle_type} ({type_confidence * 100:.0f}%)"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 190, 40), 2)
        text_y = max(25, y1 - 8)
        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (40, 190, 40),
            2,
            cv2.LINE_AA,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_path.stem}_wynik.jpg"
    if not write_image_compat(output_path, annotated):
        raise ProgramError(f"Nie udało się zapisać obrazu wynikowego: {output_path}")

    print(f"Obraz z oznaczeniami zapisano w: {output_path.resolve()}\n")
    return output_path


def main() -> int:
    print("=" * 58)
    print("   ROZPOZNAWANIE TYPU POJAZDU - OpenCV + OpenVINO")
    print("=" * 58)
    print("Kategorie: osobowy, dostawczy, ciężarowy, autobus")
    print("Wpisz ścieżkę do zdjęcia. Wpisz q, aby zakończyć.\n")

    project_dir = Path(__file__).resolve().parent
    models_dir = project_dir / "modele"
    output_dir = project_dir / "wyniki"

    try:
        detector_xml, classifier_xml = ensure_models(models_dir)
        detector, classifier = load_models(detector_xml, classifier_xml)
        print("Modele są gotowe.\n")

        while True:
            try:
                entered_path = input("Podaj ścieżkę do obrazu: ").strip().strip('"')
            except (EOFError, KeyboardInterrupt):
                print("\nZamykanie programu.")
                break

            if entered_path.lower() in {"q", "quit", "exit", "koniec"}:
                print("Zamykanie programu.")
                break
            if not entered_path:
                print("Nie podano ścieżki. Spróbuj ponownie.\n")
                continue

            image_path = Path(entered_path).expanduser()
            if not image_path.is_absolute():
                image_path = (Path.cwd() / image_path).resolve()

            try:
                process_image(image_path, detector, classifier, output_dir)
            except ProgramError as exc:
                print(f"BŁĄD: {exc}\n")

    except ProgramError as exc:
        print(f"BŁĄD: {exc}")
        return 1
    except KeyboardInterrupt:
        print("\nPrzerwano działanie programu.")
        return 130

    return 0


if __name__ == "__main__":
    sys.exit(main())
