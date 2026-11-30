#!/usr/bin/env python3
import csv
import hashlib
import importlib.util
import io
import json
import math
import sys
from collections.abc import Generator
from html import escape
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import typer
from loguru import logger
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

APP = typer.Typer(pretty_exceptions_enable=False)
STYLES = getSampleStyleSheet()
SOURCE = "https://github.com/sadekovlar/cv_book"
SEED = 73
rl_config.useA85 = False
FONT_FOLDER = Path("/usr/share/fonts/truetype/dejavu")
pdfmetrics.registerFont(TTFont("ReportSans", str(FONT_FOLDER / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("ReportSans-Bold", str(FONT_FOLDER / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily("ReportSans", normal="ReportSans", bold="ReportSans-Bold")
for STYLE in STYLES.byName.values():
    if isinstance(STYLE, ParagraphStyle):
        STYLE.fontName = "ReportSans-Bold" if STYLE.fontName.endswith("Bold") else "ReportSans"
TABLE_STYLE = ParagraphStyle("TableCell", fontName="ReportSans", fontSize=8, leading=10)
COVER_CENTER = ParagraphStyle("CoverCenter", parent=STYLES["BodyText"], alignment=1, leading=16)
COVER_PERSON = ParagraphStyle("CoverPerson", parent=STYLES["BodyText"], alignment=2, leading=18)
COURSE_REVISION = "7d645ea11bcfd3a9cd0ed128ba5a5baebeedb5ee"
REPORT_YEAR = "2026"
REPORT_TITLES = {
    1: "Практическая работа №1. Калибровка камеры телефона",
    2: "Практическая работа №2. Проекция 3D-объектов и кватернионное вращение",
    3: "Практическая работа №3. Панорама и сопоставление ключевых точек",
    4: "Практическая работа №4. Классические методы поиска линий",
}
CYLINDER_FACES = (
    (168, 199, 181, 216),
    (186, 206, 202, 223),
    (224, 206, 237, 227),
    (265, 209, 278, 226),
    (289, 207, 302, 224),
    (314, 203, 328, 222),
    (376, 192, 387, 210),
    (932, 295, 952, 315),
    (913, 318, 933, 346),
    (931, 344, 951, 372),
    (916, 375, 943, 405),
)
PLANE_FACES = (
    (403, 384, 420, 405),
    (437, 402, 456, 424),
    (494, 411, 512, 434),
    (546, 414, 563, 440),
    (579, 419, 599, 442),
    (615, 417, 634, 438),
    (680, 409, 698, 430),
    (1307, 510, 1342, 544),
    (1274, 540, 1314, 583),
    (1297, 581, 1337, 626),
    (1275, 624, 1326, 667),
)


@APP.callback()
def main() -> None:
    pass


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def output_folder(workspace: Path, lab: str) -> Path:
    folder = workspace / "outputs" / lab
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_image(path: Path, image: np.ndarray) -> None:
    if image is None or not cv2.imwrite(str(path), image):
        raise Exception(f"Cannot save image {path.name}")


def video_frame(path: Path, second: float) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise Exception(f"Cannot open video {path.name}")
        capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        success, frame = capture.read()
        if not success:
            raise Exception(f"Cannot decode frame at {second:.3f} seconds")
        return frame
    finally:
        capture.release()


def video_duration(path: Path) -> float:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) <= 0:
            raise Exception(f"Invalid video {path.name}")
        return capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()


def make_writer(path: Path, frame: np.ndarray, fps: float) -> cv2.VideoWriter:
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        raise Exception(f"Cannot create video {path.name}")
    return writer


def public_image(path: Path, kind: str) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise Exception(f"Cannot read figure {path.name}")
    height, width = image.shape[:2]
    if kind == "street":
        image = image[round(height * 0.40) :, round(width * 0.20) :]
    if kind == "panorama":
        plane = path.stem == "panorama_plane"
        regions = PLANE_FACES if plane else CYLINDER_FACES
        reference_width, reference_height = (1720, 1111) if plane else (1097, 669)
        for left, top, right, bottom in regions:
            x1, x2 = round(left * width / reference_width), round(right * width / reference_width)
            y1, y2 = round(top * height / reference_height), round(bottom * height / reference_height)
            region = image[y1:y2, x1:x2]
            blocks = cv2.resize(region, (2, 2), interpolation=cv2.INTER_AREA)
            image[y1:y2, x1:x2] = cv2.resize(blocks, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)

    if kind == "matching":
        middle = height // 2
        image = np.vstack((image[: round(middle * 0.68)], image[middle : middle + round(middle * 0.68)]))
    return image


def report_figure(path: Path, caption: str, kind: str) -> list[Any]:
    image = public_image(path, kind)
    height, width = image.shape[:2]
    scale = min(1.0, 800 / width, 1100 / height)
    image = cv2.resize(image, (round(width * scale), round(height * scale)))
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 48])
    if not success:
        raise Exception("Cannot encode report figure")
    height, width = image.shape[:2]
    factor = min(170 * mm / width, 170 * mm / height)
    figure = Image(io.BytesIO(encoded.tobytes()), width=width * factor, height=height * factor)
    return [figure, Paragraph(caption, STYLES["Caption"] if "Caption" in STYLES else STYLES["BodyText"]), Spacer(1, 5 * mm)]


def cover_page(title: str, profile: dict[str, str] | None = None) -> list[Any]:
    details = profile or {
        "student_name": "[ДАННЫЕ СКРЫТЫ]",
        "group": "[ДАННЫЕ СКРЫТЫ]",
        "teacher_name": "[ДАННЫЕ СКРЫТЫ]",
    }
    return [
        Spacer(1, 15 * mm),
        Paragraph("Национальный исследовательский технологический университет «МИСИС»", COVER_CENTER),
        Spacer(1, 30 * mm),
        Paragraph("Отчёт по дисциплине «Компьютерное зрение»", COVER_CENTER),
        Spacer(1, 8 * mm),
        Paragraph(title, STYLES["Title"]),
        Spacer(1, 30 * mm),
        Paragraph(f"Выполнил: {escape(details['student_name'])}", COVER_PERSON),
        Paragraph(f"Учебная группа: {escape(details['group'])}", COVER_PERSON),
        Paragraph(f"Проверил: {escape(details['teacher_name'])}", COVER_PERSON),
        Spacer(1, 35 * mm),
        Paragraph(REPORT_YEAR, COVER_CENTER),
        PageBreak(),
    ]


def report_table(rows: list[list[str]]) -> Table:
    widths = [max(8, min(24, max(len(str(row[index])) for row in rows))) for index in range(len(rows[0]))]
    cells = [[Paragraph(f"<b>{value}</b>" if number == 0 else str(value), TABLE_STYLE) for value in row] for number, row in enumerate(rows)]
    table = Table(cells, colWidths=[170 * mm * width / sum(widths) for width in widths], repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5edf3")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#a8b5bd")),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return table


def report_section(section: dict[str, Any]) -> list[Any]:
    story: list[Any] = []
    if section.get("heading"):
        story.append(Paragraph(section["heading"], STYLES["Heading1"]))
    for text in section.get("paragraphs", []):
        story.extend([Paragraph(text, STYLES["BodyText"]), Spacer(1, 3 * mm)])
    for label, rows in section.get("tables", []):
        story.extend(
            [
                KeepTogether([Paragraph(label, STYLES["Heading2"]), Spacer(1, 2 * mm), report_table(rows)]),
                Spacer(1, 5 * mm),
            ]
        )
    for image, caption, kind in section.get("figures", []):
        story.append(KeepTogether(report_figure(image, caption, kind)))
    return story


def page_number(canvas: Any, document: Any) -> None:
    canvas.setFont("ReportSans", 8)
    canvas.drawCentredString(105 * mm, 10 * mm, str(document.page))


def write_report(
    folder: Path,
    title: str,
    paragraphs: list[str],
    tables: list[tuple[str, list[list[str]]]],
    figures: list[tuple[Path, str, str]],
    sections: list[dict[str, Any]] | None = None,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    story = cover_page(title)
    content = sections or [{"paragraphs": paragraphs, "tables": tables, "figures": figures}]
    for section in content:
        story.extend(report_section(section))
    path = folder / "report.pdf"
    temporary = path.with_suffix(".pdf.tmp")
    document = SimpleDocTemplate(
        str(temporary),
        pagesize=(210 * mm, 297 * mm),
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=title,
        author="",
        creator="CV coursework",
    )
    document.build(story, onFirstPage=page_number, onLaterPages=page_number)
    if temporary.stat().st_size >= 500 * 1024:
        raise Exception(f"Report exceeds repository file limit {folder.name}")
    temporary.replace(path)
    logger.info("Saved {} with {} bytes", path, path.stat().st_size)


def matrix_rows(matrix: np.ndarray) -> list[list[str]]:
    return [[f"{value:.6f}" for value in row] for row in matrix]


def camera_data(workspace: Path) -> tuple[np.ndarray, np.ndarray]:
    result = read_json(workspace / "outputs/lab-1/results.json")
    return np.asarray(result["camera_matrix"]), np.asarray(result["distortion"])


def board_crop(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    x, y, width, height = cv2.boundingRect(corners)
    margin = max(10, round(max(width, height) / 6))
    return image[max(0, y - margin) : y + height + margin, max(0, x - margin) : x + width + margin]


def calibration_images(workspace: Path, result: dict[str, Any], corners: np.ndarray, second: float) -> None:
    folder = output_folder(workspace, "lab-1")
    frame = video_frame(workspace / "data/lab-1/calibration.mp4", second)
    camera = np.asarray(result["camera_matrix"])
    distortion = np.asarray(result["distortion"])
    marked = frame.copy()
    cv2.drawChessboardCorners(marked, (7, 7), corners, True)
    save_image(folder / "corners.jpg", board_crop(marked, corners))
    size = (frame.shape[1], frame.shape[0])
    maps = cv2.initUndistortRectifyMap(camera, distortion, np.eye(3), camera, size, cv2.CV_16SC2)
    remapped = cv2.remap(frame, *maps, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    updated, region = cv2.getOptimalNewCameraMatrix(camera, distortion, size, 1, size)
    adjusted = cv2.undistort(frame, camera, distortion, None, updated)
    x, y, width, height = region
    cv2.rectangle(adjusted, (x, y), (x + width, y + height), (0, 0, 255), 1)
    panels = [board_crop(image, corners) for image in (frame, remapped, adjusted)]
    minimum = min(image.shape[0] for image in panels)
    panels = [cv2.resize(image, (round(image.shape[1] * minimum / image.shape[0]), minimum)) for image in panels]
    save_image(folder / "correction-comparison.jpg", np.hstack(panels))
    saved = board_detections(workspace)
    index = int(np.argmin(abs(saved["seconds"] - second)))
    cell = float(result["cell_size_mm"]) / 1000
    points = np.zeros((100, 3), dtype=np.float64)
    points[:, :2] = np.mgrid[0:10, 0:10].T.reshape(-1, 2) * cell / 2 - 2.25 * cell
    arguments = [points, np.asarray(result["rvecs"][index]), np.asarray(result["tvecs"][index]), camera]
    distorted, _ = cv2.projectPoints(*arguments, distortion)
    ideal, _ = cv2.projectPoints(*arguments, np.zeros(5))
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(*ideal[:, 0].T, s=12, label="Без дисторсии")
    axis.scatter(*distorted[:, 0].T, s=12, marker="x", label="С дисторсией")
    axis.set(xlabel="u, пиксели", ylabel="v, пиксели", title="Проекция тестовой сетки 10 × 10")
    axis.invert_yaxis()
    axis.set_aspect("equal")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(folder / "projected-grid.jpg", dpi=140)
    plt.close(figure)


def board_detections(workspace: Path) -> dict[str, np.ndarray]:
    source = workspace / "data/lab-1/calibration.mp4"
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    folder = output_folder(workspace, "lab-1")
    cached = folder / "board-corners.npz"
    metadata = folder / "board-input.json"
    if cached.exists() and metadata.exists() and read_json(metadata)["source_sha256"] == digest:
        with np.load(cached) as saved:
            return {key: saved[key] for key in saved.files}
    original = workspace / "validation/detected-corners.npz"
    manifest = workspace / "inputs.json"
    if original.exists() and manifest.exists() and read_json(manifest)["lab-1/calibration.mp4"]["sha256"] == digest:
        with np.load(original) as saved:
            result = {key: saved[key] for key in saved.files}
    else:
        points = []
        seconds = []
        size = None
        for second, frame in sample_video(source, 1.5):
            size = [frame.shape[1], frame.shape[0]]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCorners(gray, (7, 7), flags)
            if found:
                criterion = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
                corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criterion)
            else:
                found, corners = cv2.findChessboardCornersSB(gray, (7, 7), cv2.CALIB_CB_NORMALIZE_IMAGE)
            if found:
                points.append(corners)
                seconds.append(second)
        if len(points) < 8 or size is None:
            raise Exception("At least eight complete chessboard views are required")
        result = {"image_points": np.asarray(points, np.float32), "seconds": np.asarray(seconds), "frame_size": np.asarray(size)}
    temporary = cached.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **result)
    temporary.replace(cached)
    write_json(metadata, {"source_sha256": digest})
    return result


@APP.command()
def calibrate(
    workspace: Path = typer.Option(Path(".local"), "--workspace"),
    reports: Path = typer.Option(Path("."), "--reports"),
    reuse: bool = typer.Option(False, "--reuse"),
) -> None:
    cv2.setRNGSeed(SEED)
    folder = output_folder(workspace, "lab-1")
    if reuse:
        result = read_json(folder / "results.json")
        saved = board_detections(workspace)
        errors = np.asarray(result["per_view_rms_px"])
        selected = int(np.argmin(abs(errors - np.median(errors))))
        calibration_images(workspace, result, saved["image_points"][selected], float(saved["seconds"][selected]))
        calibration_report(workspace, reports, result)
        return
    saved = board_detections(workspace)
    points = saved["image_points"]
    measurements = read_json(workspace / "measurements.json")["lab_1"]
    cell_mm = measurements["cell_size_mm"]
    if cell_mm is not None and float(cell_mm) <= 0:
        raise Exception("The measured cell side must be positive")
    scale = float(cell_mm) / 1000 if cell_mm is not None else 1.0
    grid = np.zeros((49, 3), np.float32)
    grid[:, :2] = np.mgrid[0:7, 0:7].T.reshape(-1, 2) * scale
    objects = [grid.copy() for _ in points]
    size = tuple(map(int, saved["frame_size"]))
    rms, camera, distortion, rotations, translations = cv2.calibrateCamera(objects, list(points), size, None, None)
    errors = []
    for object_points, image_points, rotation, translation in zip(objects, points, rotations, translations, strict=True):
        projected, _ = cv2.projectPoints(object_points, rotation, translation, camera, distortion)
        errors.append(float(np.sqrt(np.mean(np.sum((image_points - projected).reshape(-1, 2) ** 2, axis=1)))))
    held_out = [index for index in range(len(points)) if index % 5 == 0]
    training = [index for index in range(len(points)) if index not in held_out]
    _, train_camera, train_distortion, _, _ = cv2.calibrateCamera(
        [objects[index] for index in training],
        [points[index] for index in training],
        size,
        None,
        None,
    )
    validation = []
    for index in held_out:
        success, rotation, translation = cv2.solvePnP(objects[index], points[index], train_camera, train_distortion)
        if not success:
            raise Exception("Held-out pose fitting failed")
        projected, _ = cv2.projectPoints(objects[index], rotation, translation, train_camera, train_distortion)
        validation.append(float(np.sqrt(np.mean(np.sum((points[index] - projected).reshape(-1, 2) ** 2, axis=1)))))
    result = {
        "frame_size": list(size),
        "board_inner_corners": [7, 7],
        "cell_size_mm": cell_mm,
        "translation_unit": "metre" if cell_mm is not None else "cell",
        "views": len(points),
        "camera_matrix": camera.tolist(),
        "distortion": distortion.ravel().tolist(),
        "rms_px": float(rms),
        "held_out_rms_px": float(np.mean(validation)),
        "per_view_rms_px": errors,
        "rvecs": [value.ravel().tolist() for value in rotations],
        "tvecs": [value.ravel().tolist() for value in translations],
    }
    write_json(folder / "results.json", result)
    selected = int(np.argmin(np.abs(np.asarray(errors) - np.median(errors))))
    calibration_images(workspace, result, points[selected], float(saved["seconds"][selected]))
    storage = cv2.FileStorage(str(folder / "phone.yml"), cv2.FILE_STORAGE_WRITE)
    storage.write("K", camera)
    storage.write("D", distortion)
    storage.write("image_width", size[0])
    storage.write("image_height", size[1])
    storage.release()
    calibration_report(workspace, reports, result)


def calibration_report(workspace: Path, reports: Path, result: dict[str, Any]) -> None:
    folder = output_folder(workspace, "lab-1")
    cell = result["cell_size_mm"]
    scale_text = (
        f"Измеренная сторона клетки — {cell:g} мм. Перемещения доски указаны в метрах."
        if cell is not None
        else "Единица объектных координат равна стороне клетки: её физический размер не указан. "
        "Матрица K и коэффициенты D от масштаба не зависят. Перемещения выражены в клетках."
    )
    paragraphs = [
        (
            f"Обработано видео напечатанной шахматной доски 8 × 8 клеток, снятое телефоном с разрешением "
            f"{result['frame_size'][0]} × {result['frame_size'][1]} пикселей. Для калибровки использовано "
            f"{result['views']} кадров с полным набором из 7 × 7 внутренних углов."
        ),
        (
            "Положения углов уточнены с субпиксельной точностью. Параметры модели камеры-обскуры "
            "с тремя радиальными и двумя тангенциальными коэффициентами дисторсии найдены "
            "минимизацией ошибки репроекции."
        ),
        scale_text,
        (
            f"Среднеквадратичная ошибка (RMS) на полном наборе составляет {result['rms_px']:.4f} пикселя. "
            "Для проверки обобщения отдельная калибровка выполнена на четырёх пятых кадров. "
            "На оставшихся кадрах найдена только поза доски при фиксированных параметрах камеры. "
            f"Средняя RMS на этих кадрах — {result['held_out_rms_px']:.4f} пикселя."
        ),
        (
            "Главная точка близка к центру изображения, а фокусные расстояния по двум осям хорошо согласуются. "
            "Остаточная ошибка может быть связана со сжатием видео, съёмкой с рук и неплоскостностью мишени. "
            "Общие внутренние параметры применимы к видео, снятым той же камерой при том же увеличении."
        ),
        f"Условие и методические материалы: {SOURCE}/blob/master/homework/homework-1.pdf",
    ]
    tables = [
        (
            "Матрица внутренних параметров K, пиксели",
            [["Столбец 1", "Столбец 2", "Столбец 3"], *matrix_rows(np.asarray(result["camera_matrix"]))],
        ),
        ("Коэффициенты дисторсии", [["k1", "k2", "p1", "p2", "k3"], [f"{value:.7f}" for value in result["distortion"]]]),
    ]
    figures = [
        (folder / "corners.jpg", "Внутренние углы мишени после субпиксельного уточнения.", "board"),
        (folder / "correction-comparison.jpg", "Слева направо: исходный кадр, remap, undistort с допустимой областью.", "board"),
        (folder / "projected-grid.jpg", "Тестовая сетка 10 × 10: сравнение проекции с дисторсией и без неё.", "plot"),
    ]
    write_report(reports / "lab-1", REPORT_TITLES[1], paragraphs, tables, figures)
    write_json(reports / "lab-1/results.json", result)


def multiply_quaternions(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    scalar = first[0] * second[0] - np.dot(first[1:], second[1:])
    vector = first[0] * second[1:] + second[0] * first[1:] + np.cross(first[1:], second[1:])
    return np.concatenate(([scalar], vector))


def axis_quaternion(axis: np.ndarray, angle: float) -> np.ndarray:
    unit = axis / np.linalg.norm(axis)
    return np.concatenate(([math.cos(angle / 2)], unit * math.sin(angle / 2)))


def rotate_points(points: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    unit = quaternion / np.linalg.norm(quaternion)
    vector = unit[1:]
    return points + 2 * np.cross(vector, np.cross(vector, points) + unit[0] * points)


def project_points(points: np.ndarray, camera: np.ndarray, pitch: float, height: float) -> np.ndarray:
    x, y, z = np.asarray(points, dtype=float).T
    depth = y * math.cos(pitch) + (height - z) * math.sin(pitch)
    down = (height - z) * math.cos(pitch) - y * math.sin(pitch)
    if np.any(depth <= 0):
        raise Exception("A projected point is behind the camera")
    return np.column_stack((camera[0, 0] * x / depth + camera[0, 2], camera[1, 1] * down / depth + camera[1, 2]))


def draw_projection(frame: np.ndarray, camera: np.ndarray, pitch: float, height: float, second: float) -> np.ndarray:
    image = frame.copy()
    for lateral in (-0.76, 0.76):
        points = project_points(np.array([[lateral, 2, 0], [lateral, 25, 0]]), camera, pitch, height)
        cv2.line(image, tuple(np.rint(points[0]).astype(int)), tuple(np.rint(points[1]).astype(int)), (0, 220, 255), 3)
    vertices = np.array([[0.4, 0, 0], [0, 0.4, 0], [-0.4, 0, 0], [0, -0.4, 0], [0, 0, 0.5], [0, 0, -0.5]])
    rotation = multiply_quaternions(
        axis_quaternion(np.array([0, 0, 1]), second * 0.9),
        axis_quaternion(np.array([1, 0, 0]), 0.25 * math.sin(second)),
    )
    world = rotate_points(vertices, rotation) + np.array([0, 5, 0.8])
    pixels = project_points(world, camera, pitch, height)
    for top in (4, 5):
        for side in range(4):
            cv2.line(image, tuple(np.rint(pixels[top]).astype(int)), tuple(np.rint(pixels[side]).astype(int)), (255, 180, 40), 2)
    for side in range(4):
        cv2.line(image, tuple(np.rint(pixels[side]).astype(int)), tuple(np.rint(pixels[(side + 1) % 4]).astype(int)), (80, 255, 120), 2)
    return image


def course_scene(camera: np.ndarray, distortion: np.ndarray, height: float, pitch: float) -> dict[str, np.ndarray]:
    return {
        "K": camera,
        "D": distortion.reshape(-1, 1),
        "r": np.array([-pitch, 0.0, 0.0]),
        "t": np.array([[0.0], [-height * math.sin(pitch)], [height * math.cos(pitch)]]),
    }


def save_scene(path: Path, calibration: dict[str, np.ndarray], size: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    for key, value in calibration.items():
        storage.write(key, value)
    storage.write("image_width", size[0])
    storage.write("image_height", size[1])
    storage.release()
    text = path.read_text().replace("%YAML:1.0", "%YAML 1.1").replace(" !!opencv-matrix", "")
    path.write_text(text)


def course_project_reader(workspace: Path, calibration: dict[str, np.ndarray]) -> Any:
    road = load_course(workspace, "Module_1a/task_1.py", "original_road")
    rotating = load_course(workspace, "Module_1a/task_4.py", "original_rotation")

    class Reader(road.SeasonReader):
        def on_init(self, _file_name: str | None = None) -> bool:
            self.way_estimator = road.WayEstimator(calibration, 30)
            self.camera = rotating.Camera(rotating.Calib(calibration))
            self.object = rotating.Object3d(rotating.Point((0, 5, 0.8)), np.zeros(3), 0.7, 0.7, 0.7)
            return True

        def on_frame(self) -> bool:
            self.way_estimator.draw_way(self.frame)
            rotating.QuaternionRotate.quat_rotate(self.object, 0.03, 0.02, 0.05)
            self.object.draw(self.frame, self.camera, drawVertex=True)
            return True

    reader = Reader()
    reader.on_init()
    return reader


@APP.command()
def project(
    workspace: Path = typer.Option(Path(".local"), "--workspace"),
    reports: Path = typer.Option(Path("."), "--reports"),
    height: float = typer.Option(1.60, "--height", min=0.01),
    horizon_row: float = typer.Option(500.0, "--horizon-row"),
    height_source: str = typer.Option("estimated capture height", "--height-source"),
) -> None:
    folder = output_folder(workspace, "lab-2")
    camera, distortion = camera_data(workspace)
    pitch = math.atan((camera[1, 2] - horizon_row) / camera[1, 1])
    calibration = course_scene(camera, distortion, height, pitch)
    reader = course_project_reader(workspace, calibration)
    source = workspace / "outputs/avi/lab-2/scene.avi"
    writer = None
    snapshots = []
    try:
        for index, (second, frame) in enumerate(sample_video(source, 15)):
            reader.frame = cv2.undistort(frame, camera, distortion)
            reader.on_frame()
            if writer is None:
                writer = make_writer(folder / "projection.avi", reader.frame, 15)
            writer.write(reader.frame)
            if index in (0, 60, 120):
                image = folder / f"frame-{index}.jpg"
                save_image(image, reader.frame)
                snapshots.append((image, f"Исходные WayEstimator и Object3d, время {second:.2f} с.", "street"))
    finally:
        if writer is not None:
            writer.release()
    result = {
        "implementation": "original course classes",
        "course_revision": COURSE_REVISION,
        "duration_seconds": video_duration(source),
        "output_fps": 15,
        "camera_height_m": height,
        "height_source": height_source,
        "horizon_row_px": horizon_row,
        "pitch_degrees": math.degrees(pitch),
        "ground_line_x_m": [-0.76, 0.76],
        "ground_line_y_m": [5, 30],
        "object_centre_m": [0, 5, 0.8],
        "object_size_m": [0.7, 0.7, 0.7],
        "camera_matrix": camera.tolist(),
        "distortion": distortion.ravel().tolist(),
        "srccam_r": calibration["r"].tolist(),
        "srccam_t": calibration["t"].ravel().tolist(),
        "rotation": "original QuaternionRotate.quat_rotate with (0.03,0.02,0.05) radians per frame",
        "source_sha256": {
            name: hashlib.sha256((workspace / "upstream/Module_1a" / name).read_bytes()).hexdigest() for name in ("task_1.py", "task_4.py")
        },
    }
    write_json(folder / "results.json", result)
    save_scene(folder / "scene.yml", calibration, [720, 1280])
    save_scene(reports / "lab-2/scene.yml", calibration, [720, 1280])
    projection_report(reports, result, snapshots)


def projection_paragraphs(result: dict[str, Any]) -> list[str]:
    height = result["camera_height_m"]
    height_note = {
        "estimated capture height": "приблизительная оценка высоты объектива при съёмке",
        "assumed scene scale": "предполагаемый масштаб сцены",
    }.get(result["height_source"], result["height_source"])
    horizon_row = result["horizon_row_px"]
    pitch = math.radians(result["pitch_degrees"])
    paragraphs = [
        (
            "Для работы выбрано уличное видео дорожки: границы поверхности и свободный передний план "
            "позволяют наглядно показать перспективную проекцию. Внутренние параметры камеры "
            "и коэффициенты дисторсии взяты из ДЗ №1."
        ),
        (
            "В мировой системе координат ось X направлена вправо, Y — вперёд, Z — вверх. "
            "Линии поверхности лежат в плоскости Z = 0. Преобразование в систему камеры учитывает "
            "наклон вниз и смещение на высоту камеры, после чего применяется матрица K."
        ),
        (
            f"Линия горизонта вручную задана на строке {horizon_row:.1f}. Соответствующий наклон "
            f"составляет {math.degrees(pitch):.3f}°. Высота камеры принята равной {height:.2f} м; "
            f"источник значения — {height_note}."
        ),
        (
            "Использованы исходные WayEstimator из task_1 и Object3d, QuaternionRotate из task_4. "
            "Они объединены в одном Reader, наследующем SeasonReader. Для собственного AVI заменён "
            "только ввод кадров: дополнительные GPS/IMU-файлы не требуются. Кватернионное вращение "
            "и отрисовка вызываются из учебных классов без изменения их кода."
        ),
        (
            "Оба вида наложений строятся при единой обработке кадров. Частота выходного видео — 15 кадров/с, "
            "временной масштаб сохранён. Поза камеры фиксирована, поэтому движение телефона при съёмке "
            "ограничивает точность привязки виртуальных объектов к сцене."
        ),
        "В отчёте приведены фрагменты кадров с дорожкой и проекцией; указатель и дальний фон исключены обрезкой.",
        f"Условие и методические материалы: {SOURCE}/blob/master/homework/homework-2.pdf",
    ]
    paragraphs.extend(
        [
            (
                "Внешние параметры заданы оценкой высоты и горизонта; измеренных опорных точек для solvePnP нет. "
                "Чужие замеры из примера не использовались. В srccam r — углы Эйлера, t — смещение после поворота; "
                "это не векторы Родрига rvec/tvec из калибровки доски. Для выбранной позы r = (−pitch, 0, 0), "
                "t = (0, −H sin(pitch), H cos(pitch)). Файл scene.yml содержит K, D, r, t и размер изображения."
            ),
            (
                "В исходном WayEstimator линии чёрные, ширина 5 пикселей, начало на дальности 5 м, конец — 30 м. "
                "Размер объекта 0.7 × 0.7 × 0.7 м; приращения поворота — (0.03, 0.02, 0.05) радиана на кадр. "
                "Стиль визуализации сохранён; ночная сцена ограничивает контраст чёрных линий."
            ),
        ]
    )
    return paragraphs


def projection_report(
    reports: Path,
    result: dict[str, Any],
    snapshots: list[tuple[Path, str, str]],
) -> None:
    height = result["camera_height_m"]
    pitch = math.radians(result["pitch_degrees"])
    duration = result["duration_seconds"]
    tables = [
        (
            "Параметры сцены",
            [
                ["Величина", "Значение"],
                ["Высота камеры", f"{height:.2f} м"],
                ["Наклон", f"{math.degrees(pitch):.3f}°"],
                ["Расстояние между линиями", "1.52 м"],
                ["Центр объекта", "(0, 5, 0.8) м"],
                ["Длительность видео", f"{duration:.2f} с"],
            ],
        )
    ]
    tables.extend(
        [
            ("Матрица K, пиксели", [["Столбец 1", "Столбец 2", "Столбец 3"], *matrix_rows(np.asarray(result["camera_matrix"]))]),
            ("Коэффициенты дисторсии D", [["k1", "k2", "p1", "p2", "k3"], [f"{v:.7f}" for v in result["distortion"]]]),
            (
                "Внешние параметры srccam",
                [
                    ["Параметр", "x", "y", "z"],
                    ["r, радианы", *[f"{v:.6f}" for v in result["srccam_r"]]],
                    ["t, метры", *[f"{v:.6f}" for v in result["srccam_t"]]],
                ],
            ),
        ]
    )
    paragraphs = projection_paragraphs(result)
    write_report(reports / "lab-2", REPORT_TITLES[2], paragraphs, tables, snapshots)
    write_json(reports / "lab-2/results.json", result)


def load_course(workspace: Path, relative: str, name: str) -> Any:
    source = workspace / "upstream" / relative
    camera_path = str((workspace / "upstream/srccam").resolve())
    if camera_path not in sys.path:
        sys.path.insert(0, camera_path)
    specification = importlib.util.spec_from_file_location(name, source)
    if specification is None or specification.loader is None:
        raise Exception(f"Cannot import reference module {relative}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def sample_video(path: Path, rate: float) -> Generator[tuple[float, np.ndarray], None, None]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise Exception(f"Cannot open video {path.name}")
    native_fps = capture.get(cv2.CAP_PROP_FPS)
    expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if native_fps <= 0 or rate <= 0:
        capture.release()
        raise Exception("Invalid video sampling frequency")
    count = 0
    next_second = 0.0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                if expected > 0 and count < expected - 1:
                    raise Exception(f"Video decoding stopped early in {path.name}")
                break
            second = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if count > 0 and second <= 0:
                second = count / native_fps
            count += 1
            if second + 0.5 / native_fps >= next_second:
                yield next_second, frame
                next_second += 1 / rate
    finally:
        capture.release()


def panorama_focal_ratio(workspace: Path) -> float:
    calibration = workspace / "outputs/lab-1/results.json"
    if not calibration.exists():
        return 0.8
    values = read_json(calibration)
    image = cv2.imread(str(workspace / "data/lab-3/panorama/01.jpg"))
    if image is None:
        raise Exception("Cannot read the first panorama image")
    focal = float(values["camera_matrix"][1][1])
    return focal * image.shape[0] / values["frame_size"][1] / image.shape[1]


def panorama_results(workspace: Path) -> dict[str, Any]:
    import os
    import re
    import subprocess

    folder = output_folder(workspace, "lab-3")
    results = {}
    focal_ratio = panorama_focal_ratio(workspace)
    for detector in ("gftt", "harris", "orb"):
        command = [
            str((workspace / "python").resolve()),
            str((workspace / "upstream/Module_4a/panorama.py").resolve()),
            "--input",
            str((workspace / "data/lab-3/panorama").resolve()),
            "--out",
            str((folder / "panorama").resolve()),
            "--detector",
            detector,
            "--focal",
            str(focal_ratio),
        ]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str((workspace / "site-packages").resolve())
        logger.info("Running panorama detector {}", detector)
        completed = subprocess.run(command, env=environment, text=True, capture_output=True, check=True)
        (folder / f"panorama-{detector}.log").write_text(completed.stdout + completed.stderr)
        feature_rows = re.findall(r"^\[(\d+)\].*?:\s*(\d+)\D*$", completed.stdout, re.MULTILINE)
        pair_rows = re.findall(r"^\D+(\d)-(\d):\D+(\d+),\D+(\d+)\D*$", completed.stdout, re.MULTILINE)
        if len(feature_rows) != 4 or len(pair_rows) != 3:
            raise Exception("Unexpected panorama statistics format")
        results[detector] = {
            "focal_ratio": focal_ratio,
            "keypoints": [int(value) for _, value in feature_rows],
            "pairs": [
                {"first": int(first), "second": int(second), "matches": int(matches), "inliers": int(inliers)}
                for first, second, matches, inliers in pair_rows
            ],
        }
    write_json(folder / "panorama-results.json", results)
    return results


def matching_records(folder: Path) -> list[dict[str, Any]]:
    with (folder / "matches.csv").open(newline="") as stream:
        return [{key: value if key == "method" else float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def matching_csv_image(folder: Path) -> None:
    records = matching_records(folder)[:12]
    keys = ["seconds", "method", "points1", "points2", "matches", "inliers", "inlier_ratio"]
    cells = [
        [row[key] if key == "method" else f"{row[key]:.3f}" if key in ("seconds", "inlier_ratio") else f"{row[key]:.0f}" for key in keys]
        for row in records
    ]
    figure, axis = plt.subplots(figsize=(8, 3.8))
    axis.axis("off")
    table = axis.table(cellText=cells, colLabels=keys, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    figure.tight_layout()
    figure.savefig(folder / "csv-excerpt.jpg", dpi=160)
    plt.close(figure)


def matching_plot(folder: Path, records: list[dict[str, Any]]) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for name in ("SuperPoint", "SIFT"):
        rows = [row for row in records if row["method"] == name]
        axes[0].plot([row["seconds"] for row in rows], [row["inliers"] for row in rows], label=name)
        axes[1].plot([row["seconds"] for row in rows], [row["inlier_ratio"] for row in rows], label=name)
    axes[0].set_ylabel("Инлаеры RANSAC")
    axes[1].set_ylabel("Доля инлаеров")
    axes[1].set_xlabel("Время, с")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(folder / "matching-statistics.jpg", dpi=140)
    plt.close(figure)


def compare_videos(workspace: Path, cuda: bool) -> dict[str, Any]:
    import time

    import torch

    torch.set_num_threads(2)
    folder = output_folder(workspace, "lab-3")
    module = load_course(workspace, "Module_4b/superpoint_video_match.py", "course_matching")
    weights = workspace / "upstream/Module_4b/SuperPointPretrainedNetwork/superpoint_v1.pth"
    methods = [module.SuperPoint(str(weights), 0.015, 0.7, cuda), module.Sift(2000)]
    streams = [sample_video(workspace / "data/lab-3" / name, 15) for name in ("video-1.mp4", "video-2.mp4")]
    records = []
    writer = None
    try:
        for index, pair in enumerate(zip(*streams, strict=False)):
            second = pair[0][0]
            images = [cv2.cvtColor(cv2.resize(item[1], (640, 1136)), cv2.COLOR_BGR2GRAY) for item in pair]
            panels = []
            for method in methods:
                started = time.perf_counter()
                points1, points2, first, second_indices, mask = module.compare(method, *images)
                elapsed = (time.perf_counter() - started) * 1000
                record = {
                    "seconds": round(second, 6),
                    "method": method.name,
                    "points1": len(points1),
                    "points2": len(points2),
                    "matches": len(first),
                    "inliers": int(mask.sum()),
                    "inlier_ratio": float(mask.mean()) if len(mask) else 0.0,
                    "processing_ms": elapsed,
                }
                records.append(record)
                panels.append(module.draw(*images, points1, points2, first, second_indices, mask, method.name))
            image = np.vstack(panels)
            if writer is None:
                writer = make_writer(folder / "comparison.avi", image, 15)
            writer.write(image)
            if index in (0, 45, 90):
                save_image(folder / f"comparison-{index}.jpg", image)
            if index % 15 == 0:
                logger.info("Compared video pair {} at {:.2f} seconds", index, second)
                write_json(folder / "matching-progress.json", {"pairs": index + 1, "seconds": second})
    finally:
        for stream in streams:
            stream.close()
        if writer is not None:
            writer.release()
    if not records:
        raise Exception("No comparable video frames")
    with (folder / "matches.csv").open("w", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        csv_writer.writeheader()
        csv_writer.writerows(records)
    summaries = {}
    for method in methods:
        selected = [row for row in records if row["method"] == method.name]
        summaries[method.name] = {
            key: float(np.mean([row[key] for row in selected]))
            for key in ("points1", "points2", "matches", "inliers", "inlier_ratio", "processing_ms")
        }
    result = {
        "sample_fps": 15,
        "frame_size": [640, 1136],
        "pairs": len(records) // 2,
        "device": "cuda" if cuda else "cpu",
        "superpoint_threshold": 0.015,
        "superpoint_match_distance": 0.7,
        "sift_features": 2000,
        "sift_matcher": "mutual nearest-neighbour L2",
        "ransac_threshold_px": 3.0,
        "summary": summaries,
    }
    write_json(folder / "matching-results.json", result)
    matching_plot(folder, records)
    return result


@APP.command()
def features(
    workspace: Path = typer.Option(Path(".local"), "--workspace"),
    reports: Path = typer.Option(Path("."), "--reports"),
    cuda: bool = typer.Option(False, "--cuda"),
    reuse: bool = typer.Option(False, "--reuse"),
) -> None:
    folder = output_folder(workspace, "lab-3")
    if reuse:
        panorama = read_json(folder / "panorama-results.json")
        matching = read_json(folder / "matching-results.json")
        matching_plot(folder, matching_records(folder))
    else:
        panorama = panorama_results(workspace)
        matching = compare_videos(workspace, cuda)
    matching_csv_image(folder)
    feature_report(workspace, reports, panorama, matching)


def feature_paragraphs(panorama: dict[str, Any], matching: dict[str, Any]) -> list[str]:
    strongest = max(panorama, key=lambda name: sum(pair["inliers"] for pair in panorama[name]["pairs"]))
    sparse = min(range(3), key=lambda index: sum(values["pairs"][index]["inliers"] for values in panorama.values()))
    cleaner = max(matching["summary"], key=lambda name: matching["summary"][name]["inlier_ratio"])
    richer = max(matching["summary"], key=lambda name: matching["summary"][name]["points1"] + matching["summary"][name]["points2"])
    return [
        (
            "Часть 1. Панорама построена по четырём перекрывающимся фотографиям в порядке съёмки. "
            "Для детекторов Shi–Tomasi (gftt), Harris и FAST/ORB использованы дескрипторы ORB, "
            "отбор по отношению расстояний и геометрическое удаление выбросов. Учебная реализация "
            "применяет цилиндрическую проекцию и смешивание соседних изображений. Относительное "
            "фокусное расстояние задано по калибровке телефона в предположении общего вертикального угла обзора."
        ),
        (
            f"Наибольшую суммарную поддержку геометрически согласованных соответствий даёт {strongest}. "
            f"Самое слабое перекрытие по совокупности детекторов — пара {sparse + 1}–{sparse + 2}. "
            "На результат влияют повторяющиеся текстуры, изменение точки съёмки и глубина сцены."
        ),
        (
            "На стыках заметно двоение близких предметов. Единая проекция не полностью компенсирует "
            "перенос камеры и параллакс, зависящий от глубины. При цилиндрической проекции горизонтальный "
            "угол отображается на цилиндр, поэтому границы кадров изгибаются. Плоское представление "
            "восстанавливает прямые структуры ценой растяжения краёв."
        ),
        (
            f"Часть 2. Сравнены {matching['pairs']} пар кадров на общей временной сетке 15 Гц "
            "с разрешением 640 × 1136 пикселей. SuperPoint использует готовые веса и взаимное "
            "сопоставление дескрипторов. Для SIFT применены взаимные ближайшие соседи по L2 "
            "и задано 2000 признаков. Порог RANSAC для обоих методов равен 3 пикселям."
        ),
        (
            f"В среднем больше точек находит {richer}, а более высокую долю инлаеров даёт {cleaner}. "
            "Инлаерами называются соответствия, согласованные с геометрической моделью RANSAC. "
            "Повторяющаяся решётка колонки создаёт неоднозначные дескрипторы. Характерные контуры "
            "и надпись дают более полезные соответствия, чем однотипная сетка."
        ),
        (
            "Бюджеты признаков и пороги сопоставления методов различаются. Результаты характеризуют "
            "данную пару видеозаписей. Время включает два детектирования и сопоставление на общем CPU "
            "с двумя потоками."
        ),
        (
            "На личных фотографиях в панорамах вручную выделены области лиц и выполнена пикселизация. Кадры сравнения обрезаны ниже "
            "колонки. Статистика рассчитана по исходным изображениям до подготовки иллюстраций."
        ),
        (
            "Подписи внутри скриншотов сохранены из исходного кода: kp — число точек, "
            "matches — пары соответствий, inliers — соответствия, прошедшие RANSAC."
        ),
        "Исходная реализация SuperPoint и готовые веса: https://github.com/magicleap/SuperPointPretrainedNetwork.",
        f"Условие и методические материалы: {SOURCE}/blob/master/homework/homework-3.pdf",
    ]


def feature_report(workspace: Path, reports: Path, panorama: dict[str, Any], matching: dict[str, Any]) -> None:
    import shutil

    folder = output_folder(workspace, "lab-3")
    panorama_rows = [["Детектор", "Точки 1", "Точки 2", "Точки 3", "Точки 4", "Пара 1–2", "Пара 2–3", "Пара 3–4"]]
    for name, values in panorama.items():
        panorama_rows.append(
            [name, *map(str, values["keypoints"]), *[f"{pair['matches']} / {pair['inliers']}" for pair in values["pairs"]]]
        )
    matching_rows = [["Метод", "Точки 1", "Точки 2", "Пары", "Инлаеры", "Доля инлаеров", "Время, мс"]]
    for name, values in matching["summary"].items():
        matching_rows.append(
            [
                name,
                *[f"{values[key]:.1f}" for key in ("points1", "points2", "matches", "inliers")],
                f"{values['inlier_ratio']:.3f}",
                f"{values['processing_ms']:.1f}",
            ]
        )
    pano = folder / "panorama/gftt"
    figures = [
        (pano / "panorama.jpg", "Цилиндрическая панорама с точечной пикселизацией лиц на личных фотографиях.", "panorama"),
        (pano / "panorama_borders.jpg", "Панорама с границами исходных кадров.", "panorama"),
        (pano / "panorama_plane.jpg", "Плоское представление цилиндрической панорамы.", "panorama"),
        (folder / "comparison-45.jpg", "SuperPoint и SIFT на одной паре кадров. Зелёные отрезки — инлаеры RANSAC.", "matching"),
        (folder / "csv-excerpt.jpg", "Первые 12 строк фактического CSV: исходные имена столбцов и значения.", "plot"),
        (folder / "matching-statistics.jpg", "Число и доля инлаеров на общем интервале видео.", "plot"),
    ]
    tables = [("Панорама: число точек и соответствия / инлаеры", panorama_rows), ("Средние показатели видео", matching_rows)]
    write_report(reports / "lab-3", REPORT_TITLES[3], feature_paragraphs(panorama, matching), tables, figures)
    write_json(reports / "lab-3/results.json", {"panorama": panorama, "matching": matching})
    shutil.copyfile(folder / "matches.csv", reports / "lab-3/matches.csv")


def extract_lines(frame: np.ndarray) -> list[list[float]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 40, 255)
    found = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=15, maxLineGap=10)
    if found is None:
        return []
    lines = []
    for segment in found.reshape(-1, 4):
        x1, y1, x2, y2 = map(int, segment)
        angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        angle = min(angle, 180 - angle)
        if 4 <= angle <= 86:
            lines.append([float(x1), float(y1), float(x2), float(y2), math.hypot(x2 - x1, y2 - y1)])
    return sorted(lines, key=lambda line: line[4], reverse=True)[:15]


def vanishing_point(lines: list[list[float]], camera: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray | None, int]:
    if len(lines) < 3:
        return None, 0
    equations = []
    for x1, y1, x2, y2, _ in lines:
        equation = np.array([y1 - y2, x2 - x1, x1 * y2 - x2 * y1])
        equations.append(equation / np.linalg.norm(equation[:2]))
    equations = np.asarray(equations)
    best = None
    best_score = (-1, -1.0, -float("inf"))
    support = 0
    for first in range(len(lines)):
        for second in range(first + 1, len(lines)):
            point = np.cross(equations[first], equations[second])
            if abs(point[2]) < 1e-8:
                continue
            point = point[:2] / point[2]
            if abs(point[0] - camera[0, 2]) > size[0] * 0.35 or not -size[1] * 0.5 < point[1] < camera[1, 2] - 4:
                continue
            distances = np.abs(equations[:, :2] @ point + equations[:, 2])
            inliers = distances < 15
            count = int(inliers.sum())
            score = (
                count,
                sum(line[4] for line, keep in zip(lines, inliers, strict=True) if keep),
                -float(np.mean(distances[inliers])) if count else -float("inf"),
            )
            if count >= 3 and score > best_score:
                best, best_score, support = point, score, count
    return best, support


def view_angles(point: np.ndarray, camera: np.ndarray) -> tuple[float, float]:
    pitch = math.atan((camera[1, 2] - point[1]) / camera[1, 1])
    rotation = math.atan((point[0] - camera[0, 2]) / camera[0, 0])
    return math.degrees(pitch), math.degrees(rotation)


def ground_distance(point: np.ndarray, camera: np.ndarray, pitch: float, height: float) -> float | None:
    right = (point[0] - camera[0, 2]) / camera[0, 0]
    down = (point[1] - camera[1, 2]) / camera[1, 1]
    vertical = -math.sin(pitch) - down * math.cos(pitch)
    if vertical >= -1e-6:
        return None
    scale = -height / vertical
    return math.hypot(scale * right, scale * (math.cos(pitch) - down * math.sin(pitch)))


def draw_ground(
    frame: np.ndarray,
    lines: list[list[float]],
    point: np.ndarray,
    camera: np.ndarray,
    height: float,
    target: np.ndarray | None,
) -> np.ndarray:
    image = frame.copy()
    for line in lines:
        cv2.line(image, tuple(map(int, line[:2])), tuple(map(int, line[2:4])), (60, 180, 60), 2)
    pitch_deg, rotation_deg = view_angles(point, camera)
    pitch = math.radians(pitch_deg)
    cv2.line(image, (0, round(point[1])), (image.shape[1] - 1, round(point[1])), (0, 80, 255), 2)
    cv2.circle(image, tuple(np.rint(point).astype(int)), 6, (0, 0, 255), -1)
    for distance in (1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20):
        pixels = project_points(np.array([[-0.5, distance, 0], [0.5, distance, 0]]), camera, pitch, height)
        start, end = [tuple(np.rint(pixel).astype(int)) for pixel in pixels]
        cv2.line(image, start, end, (0, 220, 255), 2)
        cv2.putText(image, f"{distance:g} m", end, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
    if target is not None:
        measured = ground_distance(target, camera, pitch, height)
        cv2.circle(image, tuple(np.rint(target).astype(int)), 9, (255, 80, 255), 3)
        if measured is not None:
            cv2.putText(
                image,
                f"{measured:.3f} m",
                tuple(np.rint(target + [12, -15]).astype(int)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 80, 255),
                2,
                cv2.LINE_AA,
            )
    cv2.putText(
        image,
        f"pitch {pitch_deg:+.2f}  rotation {rotation_deg:+.2f} deg",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 230, 255),
        2,
        cv2.LINE_AA,
    )
    return image


def analyse_ground_video(
    workspace: Path,
    name: str,
    path: Path,
    camera: np.ndarray,
    distortion: np.ndarray,
    height: float,
    target: np.ndarray | None = None,
) -> dict[str, Any]:
    folder = output_folder(workspace, "lab-4")
    recent = []
    rows = []
    writer = None
    frame_count = 0
    snapshot_saved = False
    try:
        for index, (second, source) in enumerate(sample_video(path, 10)):
            frame = cv2.undistort(source, camera, distortion)
            lines = extract_lines(frame)
            point, support = vanishing_point(lines, camera, (frame.shape[1], frame.shape[0]))
            row: dict[str, Any] = {"seconds": second, "valid": point is not None, "support": support}
            if point is not None:
                recent.append(point)
                recent = recent[-15:]
                filtered = np.median(recent, axis=0)
                raw_pitch, raw_rotation = view_angles(point, camera)
                pitch, rotation = view_angles(filtered, camera)
                row.update(
                    {
                        "column": float(point[0]),
                        "row": float(point[1]),
                        "pitch_deg": raw_pitch,
                        "rotation_deg": raw_rotation,
                        "filtered_pitch_deg": pitch,
                        "filtered_rotation_deg": rotation,
                    }
                )
                if target is not None:
                    row["distance_m"] = ground_distance(target, camera, math.radians(pitch), height)
                image = draw_ground(frame, lines, filtered, camera, height, target)
                if index in (20, 50, 80, 150) or not snapshot_saved:
                    save_image(folder / f"{name}-{index}.jpg", image)
                    geometry = draw_ground(np.zeros_like(frame), lines, filtered, camera, height, target)
                    save_image(folder / f"{name}-{index}-geometry.jpg", geometry)
                    snapshot_saved = True
            else:
                image = frame
            if writer is None:
                writer = make_writer(folder / f"{name}.avi", image, 10)
            writer.write(image)
            rows.append(row)
            frame_count += 1
    finally:
        if writer is not None:
            writer.release()
    valid = [row for row in rows if row["valid"]]
    if len(valid) < 5:
        raise Exception(f"Insufficient valid vanishing points for {name}")
    summary: dict[str, Any] = {"sampled_frames": frame_count, "valid_frames": len(valid), "camera_height_m": height}
    for key in ("pitch_deg", "rotation_deg", "filtered_pitch_deg", "filtered_rotation_deg"):
        values = [row[key] for row in valid]
        summary[f"median_{key}"] = float(np.median(values))
        summary[f"std_{key}"] = float(np.std(values))
    if target is not None:
        distances = [row["distance_m"] for row in valid if row["distance_m"] is not None]
        summary["median_distance_m"] = float(np.median(distances))
        summary["target_pixel"] = target.tolist()
    write_json(folder / f"{name}-frames.json", rows)
    return summary


def ground_plots(workspace: Path, names: tuple[str, ...]) -> None:
    folder = output_folder(workspace, "lab-4")
    figure, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for name in names:
        rows = [row for row in read_json(folder / f"{name}-frames.json") if row["valid"]]
        axes[0].plot(
            [row["seconds"] for row in rows],
            [row["pitch_deg"] for row in rows],
            alpha=0.65,
            label={"still": "Неподвижная камера", "move": "Движущаяся камера"}[name],
        )
        axes[1].plot(
            [row["seconds"] for row in rows],
            [row["filtered_pitch_deg"] for row in rows],
            label={"still": "Неподвижная камера", "move": "Движущаяся камера"}[name],
        )
    axes[0].set_ylabel("Исходный наклон, °")
    axes[1].set_ylabel("Наклон после медианы, °")
    axes[1].set_xlabel("Время, с")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(folder / "phone-stability.jpg", dpi=140)
    plt.close(figure)


def course_ruler_frame(
    frame: np.ndarray,
    camera: np.ndarray,
    distortion: np.ndarray,
    height: float,
    target: np.ndarray | None,
    ruler: Any,
    state: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    fixed, active = ruler.undistort(frame, camera, distortion)
    lines = ruler.find_lines(fixed)
    point = ruler.GetVanishingPoint(lines) if len(lines) >= 2 else None
    accepted = bool(ruler.accept_vanishing_point(point, lines, active, fixed.shape[1]))
    if accepted:
        state.update(point)
    image = fixed.copy()
    ruler.draw_lines(image, lines)
    notes = [f"высота камеры {height:.2f} м"]
    labels = []
    row = {"valid": bool(state.ready), "accepted_update": accepted, "distance_m": None, "pitch_deg": None}
    if state.ready:
        pitch = ruler.pitch_from_row(state.row, active)
        row.update({"pitch_deg": math.degrees(pitch), "vanishing_point": [state.column, state.row]})
        ruler.draw_horizon(image, state.row, state.column)
        labels = ruler.draw_ruler(image, pitch, height, active)
        labels.append(("горизонт", 12, round(state.row) + 4))
        notes.append(f"наклон по точке схода {math.degrees(pitch):.1f}°")
        if target is not None:
            mark = cv2.undistortPoints(np.asarray(target, np.float64).reshape(1, 1, 2), camera, distortion, P=active)[0, 0]
            distance = ruler.ground_distance(float(mark[0]), float(mark[1]), pitch, height, active)
            row["distance_m"] = distance
            cv2.circle(image, tuple(np.rint(mark).astype(int)), 4, (0, 255, 255), -1, cv2.LINE_AA)
            notes.append(f"отметка {ruler.format_distance(distance)}")
    else:
        notes.append("жду точку схода прямых")
    notes.append("клик по полу — дистанция")
    return ruler.draw_text(image, notes, labels), row


def course_angle_frame(
    frame: np.ndarray,
    camera: np.ndarray,
    angles: Any,
    ruler: Any,
    reference: tuple[float, float] | None,
    projected: tuple[int, int] | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    lines = angles.GetLines(frame)
    point = angles.GetVanishingPoint(lines) if len(lines) >= 2 else None
    row = {"valid": point is not None}
    image = frame.copy()
    if point is None or not np.isfinite(point).all():
        row["valid"] = False
        return image, row
    pitch, rotation = angles.view_angles(float(point[0]), float(point[1]), camera)
    row.update({"pitch_deg": pitch, "rotation_deg": rotation, "vanishing_point": list(map(float, point))})
    for line in lines:
        cv2.line(image, (line[0], line[1]), (line[2], line[3]), (0, 255, 0), 2)
    cv2.circle(image, (int(point[0]), int(point[1])), 5, (0, 0, 255), -1)
    if projected is not None:
        cv2.circle(image, projected, 5, (255, 0, 0), -1)
    notes = [f"тангаж {pitch:+.1f}°", f"вращение {rotation:+.1f}°"]
    if reference is not None:
        row.update({"pitch_error_deg": pitch - reference[0], "rotation_error_deg": rotation - reference[1]})
        notes.extend([f"ошибка тангажа {pitch - reference[0]:+.1f}°", f"ошибка вращения {rotation - reference[1]:+.1f}°"])
    return ruler.draw_text(image, notes, []), row


def course_video_summary(rows: list[dict[str, Any]], fps: float, height: float) -> dict[str, Any]:
    valid = [row for row in rows if row["valid"]]
    result = {"sampled_frames": len(rows), "valid_frames": len(valid), "input_fps": fps, "camera_height_m": height}
    if not valid:
        raise Exception("The original course algorithm produced no valid frames")
    for key in ("pitch_deg", "rotation_deg", "distance_m"):
        values = [row[key] for row in valid if row.get(key) is not None]
        if values:
            result[f"median_{key}"] = float(np.median(values))
            result[f"std_{key}"] = float(np.std(values))
    if "accepted_update" in rows[0]:
        result["accepted_updates"] = sum(row["accepted_update"] for row in rows)
    return result


def analyse_course_video(
    workspace: Path,
    name: str,
    source: Path,
    camera: np.ndarray,
    distortion: np.ndarray,
    height: float,
    target: np.ndarray | None = None,
    calibration: Any = None,
) -> dict[str, Any]:
    sys.path.insert(0, str((workspace / "upstream/Module_5").resolve()))
    angles = load_course(workspace, "Module_5/vanishing_point.py", "original_angles")
    ruler = load_course(workspace, "Module_5/ground_ruler.py", "original_ruler")
    folder = output_folder(workspace, "lab-4")
    state = ruler.VanishingPoint()
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise Exception(f"Cannot open course input {source.name}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    writers = {}
    records = {"ruler": [], "angles": []}
    reference, projected = None, None
    if calibration is not None:
        model = angles.Camera(calibration)
        reference = angles.view_angles(*angles.project_point(model, (0, 1e6, 0)), camera)
        projected = model.project_point_3d_to_2d(angles.Point3d((0, 100, 0)))
    try:
        for index in range(int(capture.get(cv2.CAP_PROP_FRAME_COUNT))):
            ok, frame = capture.read()
            if not ok:
                raise Exception(f"Cannot decode course frame {index} of {source.name}")
            outputs = {
                "ruler": course_ruler_frame(frame, camera, distortion, height, target, ruler, state),
                "angles": course_angle_frame(frame, camera, angles, ruler, reference, projected),
            }
            for kind, (image, row) in outputs.items():
                row.update({"frame": index, "seconds": index / fps})
                records[kind].append(row)
                if kind not in writers:
                    writers[kind] = make_writer(folder / f"{kind}-{name}.avi", image, fps)
                writers[kind].write(image)
                if index in (20, 50, 80, 150):
                    save_image(folder / f"{kind}-{name}-{index}.jpg", image)
    finally:
        capture.release()
        for writer in writers.values():
            writer.release()
    summaries = {}
    for kind, rows in records.items():
        write_json(folder / f"{kind}-{name}-frames.json", rows)
        summaries[kind] = course_video_summary(rows, fps, height)
    if reference is not None:
        summaries["angles"].update(
            {
                "calibrated_pitch_deg": reference[0],
                "calibrated_rotation_deg": reference[1],
                "pitch_error_deg": summaries["angles"]["median_pitch_deg"] - reference[0],
                "rotation_error_deg": summaries["angles"]["median_rotation_deg"] - reference[1],
            }
        )
    logger.info("Completed original course pipelines for {}", name)
    return summaries


@APP.command()
def ground(
    workspace: Path = typer.Option(Path(".local"), "--workspace"),
    reports: Path = typer.Option(Path("."), "--reports"),
    target_x: float = typer.Option(370.0, "--target-x"),
    target_y: float = typer.Option(879.0, "--target-y"),
    reuse: bool = typer.Option(False, "--reuse"),
) -> None:
    folder = output_folder(workspace, "lab-4")
    if reuse:
        result = read_json(folder / "results.json")
        if result.get("implementation") != "original course functions":
            raise Exception("Run ground without --reuse to generate the original course results")
    else:
        camera, distortion = camera_data(workspace)
        measurements = read_json(workspace / "measurements.json")["lab_4"]
        height = measurements["camera_height_m"]
        result = {"implementation": "original course functions", "course_revision": COURSE_REVISION}
        for name in ("still", "move"):
            target = np.array([target_x, target_y]) if name == "still" else None
            result[name] = analyse_course_video(
                workspace, name, workspace / f"outputs/avi/lab-4/{name}.avi", camera, distortion, height, target
            )
        sys.path.insert(0, str((workspace / "upstream/Module_5").resolve()))
        source = load_course(workspace, "Module_5/vanishing_point.py", "course_reference")
        storage = workspace / "data/reference/leftImage.yml"
        calib = source.Calib(source.CalibReader(file_name=str(storage), param=["K", "D", "r", "t"]).read())
        ruler = load_course(workspace, "Module_5/ground_ruler.py", "height_reference")
        values = ruler.read_storage(storage)
        result["reference"] = analyse_course_video(
            workspace,
            "reference",
            workspace / "data/reference/trm.169.007.avi",
            np.asarray(calib.K),
            np.asarray(calib.D),
            ruler.camera_height(values["r"], values["t"]),
            calibration=calib,
        )
        still = result["still"]["ruler"]
        actual = measurements["floor_distance_to_target_m"]
        still.update(
            {
                "tape_distance_m": actual,
                "signed_error_m": still["median_distance_m"] - actual,
                "absolute_error_m": abs(still["median_distance_m"] - actual),
            }
        )
        result["source_sha256"] = {
            name: hashlib.sha256((workspace / "upstream/Module_5" / name).read_bytes()).hexdigest()
            for name in ("ground_ruler.py", "vanishing_point.py")
        }
        write_json(folder / "results.json", result)
    course_ground_plots(workspace)
    ground_report(workspace, reports, result)


def ground_paragraphs(still: dict[str, Any]) -> list[str]:
    return [
        (
            "<b>1. Сглаживание и подавление немаксимумов.</b> Гауссово размытие подавляет шум перед "
            "вычислением градиента. Подавление немаксимумов оставляет локальные гребни градиента "
            "вдоль его направления, формируя тонкую и точно локализованную границу Canny."
        ),
        (
            "<b>2. Нормальная форма Хафа.</b> Уравнение ρ = x cos(θ) + y sin(θ) задаёт любую прямую "
            "конечными параметрами. Для вертикальной прямой в форме y = mx + b наклон m бесконечен; "
            "нормальная форма позволяет строить ограниченный аккумулятор голосов."
        ),
        (
            "<b>3. Перебор пар линий.</b> GetVanishingPoint вычисляет пересечения всех пар и выбирает "
            "минимум корня суммы квадратов расстояний до всех отобранных линий. Одиночный выброс "
            "обычно проигрывает согласованной группе, но математической гарантии устойчивости нет: "
            "группа ложных линий или сильный выброс могут сместить оценку. Это полный перебор, а не случайная выборка."
        ),
        (
            "<b>4. Высота и тангаж.</b> При Z = H / tan(α) относительная ошибка высоты равна ΔH/H "
            "и одинакова на всех дистанциях. Для угловой ошибки точная чувствительность равна "
            "H / sin²(α); в дальней зоне |ΔZ| ≈ Z²/H · |Δα|, где Δα задана в радианах. "
            "Ошибка наклона поэтому особенно опасна вдали. Для замера нужен неподвижный телефон без крена."
        ),
    ]


def select_snapshot(folder: Path, name: str, desired: int, geometry: bool = False) -> Path:
    suffix = "-geometry.jpg" if geometry else ".jpg"
    candidates = []
    for path in folder.glob(f"{name}-*{suffix}"):
        parts = path.stem.split("-")
        if len(parts) == (3 if geometry else 2) and parts[1].isdigit():
            candidates.append((abs(int(parts[1]) - desired), path))
    if not candidates:
        raise Exception(f"No valid illustration is available for {name}")
    return min(candidates)[1]


def course_ground_plots(workspace: Path) -> None:
    folder = output_folder(workspace, "lab-4")
    figure, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for name in ("still", "move"):
        rows = [row for row in read_json(folder / f"angles-{name}-frames.json") if row["valid"]]
        label = {"still": "Неподвижная камера", "move": "Движущаяся камера"}[name]
        for axis, key in zip(axes, ("pitch_deg", "rotation_deg"), strict=True):
            axis.plot([row["seconds"] for row in rows], [row[key] for row in rows], label=label)
    axes[0].set_ylabel("Тангаж, °")
    axes[1].set_ylabel("Вращение, °")
    axes[1].set_xlabel("Время, с")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(folder / "phone-stability.jpg", dpi=140)
    plt.close(figure)


def ground_report_tables(result: dict[str, Any]) -> tuple[list[list[str]], list[list[str]], list[list[str]]]:
    still = result["still"]["ruler"]
    reference = result["reference"]["angles"]
    distance = [
        ["Величина", "Значение"],
        ["Высота объектива", "0.600 м"],
        ["Замер рулеткой", "1.500 м"],
        ["Медиана расстояния по клику", f"{still['median_distance_m']:.3f} м"],
        ["Ошибка со знаком", f"{still['signed_error_m']:+.3f} м"],
        ["Абсолютная ошибка", f"{still['absolute_error_m']:.3f} м"],
        ["Кадры с оценкой / все", f"{still['valid_frames']} / {still['sampled_frames']}"],
        ["Принятые обновления точки схода", str(still["accepted_updates"])],
    ]
    stability = [["Камера", "Кадры", "Медиана тангажа", "СКО тангажа", "СКО вращения"]]
    for name in ("still", "move"):
        row = result[name]["angles"]
        stability.append(
            [
                {"still": "Неподвижная", "move": "Движущаяся"}[name],
                f"{row['valid_frames']}/{row['sampled_frames']}",
                f"{row['median_pitch_deg']:.3f}",
                f"{row['std_pitch_deg']:.3f}",
                f"{row['std_rotation_deg']:.3f}",
            ]
        )
    angles = [
        ["Угол", "Медиана по видео", "Калибровка", "Ошибка"],
        [
            "Тангаж",
            f"{reference['median_pitch_deg']:.3f}",
            f"{reference['calibrated_pitch_deg']:.3f}",
            f"{reference['pitch_error_deg']:+.3f}",
        ],
        [
            "Вращение",
            f"{reference['median_rotation_deg']:.3f}",
            f"{reference['calibrated_rotation_deg']:.3f}",
            f"{reference['rotation_error_deg']:+.3f}",
        ],
    ]
    return distance, stability, angles


def control_angle_table(folder: Path) -> list[list[str]]:
    row = read_json(folder / "angles-reference-frames.json")[150]
    result = read_json(folder / "results.json")["reference"]["angles"]
    return [
        ["Угол", "Кадр 150", "Калибровка", "Ошибка"],
        ["Тангаж", f"{row['pitch_deg']:.3f}", f"{result['calibrated_pitch_deg']:.3f}", f"{row['pitch_error_deg']:+.3f}"],
        ["Вращение", f"{row['rotation_deg']:.3f}", f"{result['calibrated_rotation_deg']:.3f}", f"{row['rotation_error_deg']:+.3f}"],
    ]


def ground_input_section() -> dict[str, Any]:
    return {
        "heading": "1. Цель и исходные данные",
        "paragraphs": [
            (
                "Работа состоит из двух последовательных задач на одних собственных видео коридора: неподвижном "
                "и снятом при медленном движении вперёд. Высота объектива 0.60 м и горизонтальная дистанция "
                "до ближайшего края укулеле 1.50 м измерены при съёмке. Используется своя калибровка из ПЗ №1."
            ),
            (
                "Оба собственных ролика переведены в AVI без звука с частотой 15 кадров/с. Контрольная запись "
                "трамвая и leftImage.yml взяты из учебного набора. Все кадры входных AVI обработаны; "
                "калибровка трамвая не подставляется вместо параметров телефона."
            ),
        ],
    }


def ground_report(workspace: Path, reports: Path, result: dict[str, Any]) -> None:
    folder = output_folder(workspace, "lab-4")
    still = result["still"]["ruler"]
    distance, stability, angles = ground_report_tables(result)
    sections = [
        ground_input_section(),
        {
            "heading": "2. Задача 1. Виртуальная линейка",
            "paragraphs": [
                (
                    "Вызваны неизменённые функции ground_ruler.py: undistort, find_lines, GetVanishingPoint, "
                    "accept_vanishing_point, VanishingPoint, draw_lines, draw_horizon, draw_ruler и draw_text. "
                    "Медиана по 15 принятым точкам и сохранение последней оценки при отклонении нового кадра "
                    "работают как в исходном скрипте. Штрихи идут через метр, подписи — через пять метров."
                ),
                (
                    "Для клика заранее выбрана точка (370, 879) исходного кадра у ближайшего края объекта. "
                    "Она преобразована вместе с изображением в систему исправленной камеры. Расстояние вычисляет "
                    "исходная ground_distance. Панель программы округляет его до 0.1 м; таблица показывает медиану "
                    "точных значений на всех кадрах. Отдельная иллюстрация и медиана могут немного различаться."
                ),
            ],
            "tables": [("Сверка с рулеткой", distance)],
            "figures": [
                (folder / "ruler-still-50.jpg", "Неподвижный ролик: исходная линейка и выбранная отметка, кадр 50.", "phone"),
                (folder / "ruler-move-50.jpg", "Тот же коридор при движении: исходная отрисовка линейки, кадр 50.", "phone"),
            ],
        },
        {
            "heading": "3. Задача 2. Точка схода и углы",
            "paragraphs": [
                (
                    "Использованы GetLines, FilterLines и GetVanishingPoint из vanishing_point.py. Последняя "
                    "функция выбирает минимум суммарной квадратичной невязки пересечений всех пар. "
                    "Цвета и геометрия исходной визуализации сохранены: зелёные линии, красная точка схода, "
                    "синяя проекция (0, 100, 0) для контрольного трамвая. Русские панели рисует штатная draw_text."
                ),
                (
                    "Тангаж равен atan((cy − v)/fy), вращение — atan((u − cx)/fx). На телефоне оценивается "
                    "устойчивость углов, поскольку независимая внешняя калибровка коридора не измерялась. "
                    "Ошибки относительно известной позы приведены только для трамвая. Таблица обобщает весь ролик; "
                    "подписи на кадре относятся к одному отсчёту. Ложные группы линий могут давать выбросы."
                ),
            ],
            "tables": [
                ("Устойчивость телефона, градусы", stability),
                ("Контроль трамвая, градусы", angles),
                ("Контрольный кадр 150, градусы", control_angle_table(folder)),
            ],
            "figures": [
                (folder / "angles-still-50.jpg", "Неподвижная камера: линии, точка схода и углы, кадр 50.", "phone"),
                (folder / "angles-move-50.jpg", "Движущаяся камера: тот же алгоритм, кадр 50.", "phone"),
                (folder / "angles-reference-150.jpg", "Трамвай: исходная визуализация углов и ошибок, кадр 150.", "reference"),
                (folder / "phone-stability.jpg", "Изменение исходных углов телефона по времени.", "plot"),
            ],
        },
        {"heading": "4. Ответы на вопросы", "paragraphs": ground_paragraphs(still)},
        {
            "heading": "5. Вывод и воспроизводимость",
            "paragraphs": [
                (
                    f"Полученное расстояние {still['median_distance_m']:.3f} м отличается от рулетки на "
                    f"{still['absolute_error_m']:.3f} м. Пересчёт выполнен исходными функциями учебного проекта. "
                    "Новые числа относятся к этому алгоритму, а не к прежней собственной реализации."
                ),
                (
                    f"Повторный запуск: python main.py ground. Ревизия курса: {COURSE_REVISION}. "
                    f"Условие: {SOURCE}/blob/master/homework/homework-4.pdf"
                ),
            ],
        },
    ]
    sections[-1]["paragraphs"].append(
        "Сырые углы неподвижной камеры имеют заметные выбросы: рисунок пола и предметы дают ложные направления. "
        "Медиана в исходной линейке снижает их влияние; в движении разброс сырых углов существенно выше."
    )
    write_report(reports / "lab-4", REPORT_TITLES[4], [], [], [], sections=sections)
    write_json(reports / "lab-4/results.json", result)


@APP.command()
def normalize(workspace: Path = typer.Option(Path(".local"), "--workspace")) -> None:
    import subprocess

    folder = output_folder(workspace, "avi")
    for source in sorted((workspace / "data").rglob("*.mp4")):
        relative = source.relative_to(workspace / "data")
        target = (folder / relative).with_suffix(".avi")
        metadata = target.with_suffix(".json")
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if target.exists() and metadata.exists() and read_json(metadata)["source_sha256"] == digest:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".avi.tmp")
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-an",
            "-c:v",
            "mjpeg",
            "-q:v",
            "3",
            "-r",
            "15",
            "-threads",
            "2",
            "-f",
            "avi",
            str(temporary),
        ]
        logger.info("Running {}", command)
        subprocess.run(command, check=True)
        if abs(video_duration(temporary) - video_duration(source)) > 0.15:
            raise Exception("AVI conversion changed the capture duration")
        temporary.replace(target)
        write_json(metadata, {"source_sha256": digest, "fps": 15, "audio": False})
        logger.info("Prepared AVI for {}", relative)


@APP.command()
def personal(
    workspace: Path = typer.Option(Path(".local"), "--workspace"),
    reports: Path = typer.Option(Path("."), "--reports"),
) -> None:
    import subprocess
    import tempfile

    profile = read_json(workspace / "submission-profile.json")
    for number in range(1, 5):
        source = reports / f"lab-{number}/report.pdf"
        output = workspace / "submission" / f"lab-{number}.pdf"
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            temporary = Path(directory)
            title = REPORT_TITLES[number]
            cover = temporary / "cover.pdf"
            document = SimpleDocTemplate(
                str(cover),
                pagesize=(210 * mm, 297 * mm),
                leftMargin=20 * mm,
                rightMargin=20 * mm,
                topMargin=16 * mm,
                bottomMargin=16 * mm,
                title=title,
                author="",
                creator="CV coursework",
            )
            document.build(cover_page(title, profile)[:-1], onFirstPage=page_number)
            command = ["pdfseparate", "-f", "2", str(source), str(temporary / "body-%d.pdf")]
            logger.info("Running {}", command)
            subprocess.run(command, check=True, capture_output=True)
            pages = sorted(temporary.glob("body-*.pdf"), key=lambda path: int(path.stem.split("-")[-1]))
            command = ["pdfunite", str(cover), *map(str, pages), str(temporary / "submission.pdf")]
            logger.info("Running {}", command)
            subprocess.run(command, check=True, capture_output=True)
            (temporary / "submission.pdf").replace(output)
        output.chmod(0o600)
        logger.info("Prepared private submission for lab {}", number)


if __name__ == "__main__":
    try:
        cv2.setNumThreads(2)
        APP()
    except Exception:
        logger.exception("Processing failed")
        raise SystemExit(1) from None
