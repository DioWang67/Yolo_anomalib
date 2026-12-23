"""A new model from images an engineer picked: lay out, check labels, hand off.

Retraining continues the deployed model on reviewed production images. A new
model starts from the generic pretrained base on images picked from disk ---
for a product the station has never run, or to start an existing one over ---
and is labelled here before anything is sent to training.

Each job keeps its data apart from ``data/<product>/<area>``, which holds the
accumulated retraining set, so a new model learns from exactly the images it
was given::

    <training data>/new_models/<job_id>/            the handoff's data root
        .labelling/images/  .labelling/labels/      what LabelImg works on
        .labelling/job.json                         the draft record
        <product>/<area>/raw/images, raw/labels     written on submission
        <product>/<area>/metadata/review_dataset_manifest.csv
        .operator_handoff/jobs/<job_id>/handoff.json, status.json

Labelling happens in ``.labelling`` and only labelled pairs are copied into
``raw`` on submission: an image left in ``raw`` without a label would be
trained on as an image with nothing in it.

No Qt here; the 新模型 page drives it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from core.services.model_config_editor import load_model_config, save_calibration_settings, update_model_config
from core.services.production_rules import resolve_production_rules

JOB_KIND_NEW_MODEL = "new_model"
NEW_MODELS_DIRNAME = "new_models"
LABELLING_DIRNAME = ".labelling"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")

#: The training side splits by source image and requires at least 3 / 5 / 10
#: images in train / val / test (``OPERATOR_MIN_IMAGES_PER_SPLIT``), so fewer
#: than 18 labelled images can never pass its readiness check. 20 leaves room
#: for the splitter's rounding instead of failing after the job is queued.
MIN_LABELLED_IMAGES = 20

#: A from-scratch model on a few dozen images; on a CPU-only station each
#: epoch takes minutes (46 images ~4.5 min in the 2026-12-01 walkthrough), so
#: the default is a first try, not the longest useful run.
DEFAULT_EPOCHS = 50
DEFAULT_BATCH = 8
DEFAULT_IMGSZ = 640
DEFAULT_AUGMENTATIONS_PER_IMAGE = 10


class NewModelJobError(ValueError):
    """The request or the job's files cannot make a valid new-model job."""


@dataclass(frozen=True)
class NewModelJob:
    """Where one new-model job's files live; all paths derive from these."""

    job_id: str
    product: str
    area: str
    class_names: tuple[str, ...]
    data_root: Path
    created_at: str = ""
    #: Whether the station already ran this product/area when the job began.
    #: Decides where the deployed model goes next, and must not change when
    #: the new product shows up in the station's list after deployment.
    existing_product: bool = False

    @property
    def labelling_dir(self) -> Path:
        return self.data_root / LABELLING_DIRNAME

    @property
    def image_dir(self) -> Path:
        return self.labelling_dir / "images"

    @property
    def label_dir(self) -> Path:
        return self.labelling_dir / "labels"

    @property
    def record_path(self) -> Path:
        return self.labelling_dir / "job.json"

    @property
    def annotation_request_path(self) -> Path:
        return self.labelling_dir / "annotation_request.json"

    @property
    def dataset_root(self) -> Path:
        return self.data_root / self.product / self.area

    @property
    def job_dir(self) -> Path:
        return self.data_root / ".operator_handoff" / "jobs" / self.job_id

    @property
    def handoff_path(self) -> Path:
        return self.job_dir / "handoff.json"

    @property
    def status_path(self) -> Path:
        return self.job_dir / "status.json"

    @property
    def submitted(self) -> bool:
        return self.handoff_path.is_file()

    def images(self) -> list[Path]:
        if not self.image_dir.is_dir():
            return []
        return sorted(
            path for path in self.image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )


@dataclass(frozen=True)
class LabelProgress:
    """How far labelling has got, and what would stop training."""

    total: int
    labelled: int
    empty: int
    problems: tuple[str, ...]

    @property
    def unlabelled(self) -> int:
        return self.total - self.labelled

    @property
    def ready(self) -> bool:
        return self.labelled >= MIN_LABELLED_IMAGES and not self.problems


# -- validation ------------------------------------------------------------------


def validate_segment(value: str, field_name: str) -> str:
    """The training side's rule for a product or area name, plus no leading dot.

    It becomes a folder name on both sides; the leading dot is refused so a
    product can never collide with the job's own ``.labelling`` folder.
    """
    cleaned = str(value or "").strip()
    if not cleaned:
        raise NewModelJobError(f"{field_name}不可空白")
    if cleaned.startswith(".") or any(
        not (character.isalnum() or character in "._-") for character in cleaned
    ):
        raise NewModelJobError(
            f"{field_name}只能用英數字、底線、連字號與點（不可以點開頭）：{cleaned!r}"
        )
    return cleaned


def normalize_class_names(names: Iterable[str]) -> tuple[str, ...]:
    """Ordered, non-empty, unique; the order is the class ID."""
    cleaned = tuple(str(name).strip() for name in names if str(name).strip())
    if not cleaned:
        raise NewModelJobError("請至少填一個類別名稱")
    duplicates = sorted({name for name in cleaned if cleaned.count(name) > 1})
    if duplicates:
        raise NewModelJobError("類別名稱重複：" + "、".join(duplicates))
    if any("," in name or "\n" in name for name in cleaned):
        raise NewModelJobError("類別名稱不可包含逗號或換行")
    return cleaned


def class_schema_hash(class_names: Sequence[str]) -> str:
    """The checksum both projects use for an ordered class list."""
    serialized = json.dumps(
        [str(name) for name in class_names], ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


# -- creating and finding jobs ----------------------------------------------------


def new_models_root(training_data: str | Path) -> Path:
    return Path(training_data).expanduser().resolve() / NEW_MODELS_DIRNAME


def create_new_model_job(
    training_data: str | Path,
    *,
    product: str,
    area: str,
    class_names: Iterable[str],
    images: Sequence[str | Path],
    existing_product: bool = False,
    job_id: str | None = None,
) -> NewModelJob:
    """Start a draft job and copy the picked images into it."""
    product = validate_segment(product, "產品名稱")
    area = validate_segment(area, "工位")
    names = normalize_class_names(class_names)
    if not images:
        raise NewModelJobError("請先選擇圖片")
    identifier = job_id or _new_job_id()
    job = NewModelJob(
        job_id=identifier,
        product=product,
        area=area,
        class_names=names,
        data_root=new_models_root(training_data) / identifier,
        created_at=datetime.now(timezone.utc).isoformat(),
        existing_product=bool(existing_product),
    )
    if job.data_root.exists():
        raise NewModelJobError(f"工作資料夾已存在：{job.data_root}")
    job.image_dir.mkdir(parents=True)
    job.label_dir.mkdir(parents=True)
    _write_json_atomic(
        job.record_path,
        {
            "schema_version": 1,
            "job_kind": JOB_KIND_NEW_MODEL,
            "job_id": job.job_id,
            "product": job.product,
            "area": job.area,
            "class_names": list(job.class_names),
            "created_at": job.created_at,
            "existing_product": job.existing_product,
        },
    )
    add_images(job, images)
    return job


def add_images(job: NewModelJob, images: Sequence[str | Path]) -> int:
    """Copy more images into a draft; returns how many were new.

    Named by content, so the same photo picked twice is kept once and a later
    rename on disk cannot make two samples of one image.
    """
    if job.submitted:
        raise NewModelJobError("已送出訓練的工作不能再加圖片")
    present = {path.stem for path in job.images()}
    added = 0
    for source in images:
        path = Path(source)
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            raise NewModelJobError(f"不是可用的圖片檔：{path}")
        stem = f"{job.product}_{job.area}_{_sha256(path)[:16]}"
        if stem in present:
            continue
        shutil.copy2(path, job.image_dir / f"{stem}{path.suffix.lower()}")
        present.add(stem)
        added += 1
    return added


def load_draft_jobs(training_data: str | Path) -> list[NewModelJob]:
    """Every new-model job not yet submitted, newest first."""
    root = new_models_root(training_data)
    if not root.is_dir():
        return []
    return sorted(
        (job for job in _read_jobs(root) if not job.submitted),
        key=lambda job: job.created_at,
        reverse=True,
    )


def _read_jobs(root: Path) -> list[NewModelJob]:
    return [job for job in (read_job(path) for path in root.iterdir() if path.is_dir()) if job]


def discard_draft(job: NewModelJob) -> None:
    """Delete a draft that was never submitted, and nothing else."""
    if job.submitted:
        raise NewModelJobError("已送出訓練的工作不能刪除")
    root = job.data_root.resolve()
    if root.parent.name != NEW_MODELS_DIRNAME or root.name != job.job_id:
        raise NewModelJobError(f"拒絕刪除非新模型工作資料夾：{root}")
    shutil.rmtree(root)


def read_job(data_root: Path) -> NewModelJob | None:
    """The job whose data root this is, or ``None`` if it has no readable record."""
    record_path = data_root / LABELLING_DIRNAME / "job.json"
    try:
        payload = json.loads(record_path.read_text(encoding="utf-8"))
        return NewModelJob(
            job_id=str(payload["job_id"]),
            product=str(payload["product"]),
            area=str(payload["area"]),
            class_names=tuple(str(name) for name in payload["class_names"]),
            data_root=data_root.resolve(),
            created_at=str(payload.get("created_at") or ""),
            existing_product=bool(payload.get("existing_product", False)),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError):
        return None


# -- labelling --------------------------------------------------------------------


def write_annotation_request(job: NewModelJob) -> Path:
    """The file the training launcher's ``--label`` reads (picture_tool.annotate)."""
    _write_json_atomic(
        job.annotation_request_path,
        {
            "images": str(job.image_dir),
            "labels": str(job.label_dir),
            "classes": list(job.class_names),
        },
    )
    return job.annotation_request_path


def label_progress(job: NewModelJob) -> LabelProgress:
    """Count labelled images and find every label training would reject.

    An image with no label file has not been looked at and is left out. A
    saved empty label is a deliberate "nothing here" and counts. LabelImg
    appends any class typed in its dialog to its own list, so an out-of-range
    class ID is the usual problem, and is named per file and line.
    """
    labelled = empty = 0
    problems: list[str] = []
    count = len(job.class_names)
    images = job.images()
    for image in images:
        label = job.label_dir / f"{image.stem}.txt"
        if not label.is_file():
            continue
        try:
            lines = [line for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, UnicodeDecodeError) as exc:
            problems.append(f"{image.name}：無法讀取標註（{exc}）")
            continue
        labelled += 1
        if not lines:
            empty += 1
            continue
        for number, line in enumerate(lines, start=1):
            problem = _label_line_problem(line, count)
            if problem:
                problems.append(f"{image.name} 第 {number} 行：{problem}")
    return LabelProgress(total=len(images), labelled=labelled, empty=empty, problems=tuple(problems))


def _label_line_problem(line: str, class_count: int) -> str:
    parts = line.split()
    if len(parts) != 5:
        return "格式錯誤（應為 類別 x y 寬 高）"
    try:
        class_id = int(parts[0])
        x, y, width, height = (float(value) for value in parts[1:])
    except ValueError:
        return "格式錯誤（數值無法解讀）"
    if not 0 <= class_id < class_count:
        return f"類別編號 {class_id} 不在類別清單內（共 {class_count} 類）；可能在標註時新增了類別"
    if not all(0.0 <= value <= 1.0 for value in (x, y, width, height)) or width <= 0 or height <= 0:
        return "框的座標超出影像範圍"
    return ""


# -- submission -------------------------------------------------------------------


def submit_new_model_job(
    job: NewModelJob,
    *,
    inference_models_dir: str | Path,
    inference_station_data_dir: str | Path,
    inference_project_root: str | Path,
    epochs: int = DEFAULT_EPOCHS,
    batch: int = DEFAULT_BATCH,
    imgsz: int = DEFAULT_IMGSZ,
    augmentations_per_image: int = DEFAULT_AUGMENTATIONS_PER_IMAGE,
) -> Path:
    """Copy the labelled pairs into the dataset and write the handoff.

    Returns the handoff path for ``launch_retraining_worker``. Refuses a job
    that would only fail the training side's readiness check later.
    """
    if job.submitted:
        raise NewModelJobError("這個工作已經送出訓練")
    progress = label_progress(job)
    if progress.problems:
        raise NewModelJobError("標註有問題，請先修正：\n" + "\n".join(progress.problems[:10]))
    if progress.labelled < MIN_LABELLED_IMAGES:
        raise NewModelJobError(
            f"至少需要 {MIN_LABELLED_IMAGES} 張已標註圖片，目前 {progress.labelled} 張"
        )

    raw_images = job.dataset_root / "raw" / "images"
    raw_labels = job.dataset_root / "raw" / "labels"
    metadata = job.dataset_root / "metadata"
    if job.dataset_root.exists():
        # A submission that failed half-way: rebuild it from the labelling folder.
        shutil.rmtree(job.dataset_root)
    for folder in (raw_images, raw_labels, metadata):
        folder.mkdir(parents=True)

    names_json = json.dumps(list(job.class_names), ensure_ascii=False, separators=(",", ":"))
    schema_hash = class_schema_hash(job.class_names)
    rows: list[dict[str, str]] = []
    for image in job.images():
        label = job.label_dir / f"{image.stem}.txt"
        if not label.is_file():
            continue
        image_copy = raw_images / image.name
        label_copy = raw_labels / label.name
        shutil.copy2(image, image_copy)
        shutil.copy2(label, label_copy)
        empty = not label.read_text(encoding="utf-8").strip()
        rows.append(
            {
                "sample_id": image.stem,
                "source_image": str(image),
                "output_image": str(image_copy),
                "output_label": str(label_copy),
                "annotation_status": "verified_empty" if empty else "verified_annotation",
                "image_sha256": _sha256(image),
                "product": job.product,
                "area": job.area,
                "class_names_json": names_json,
                "class_schema_hash": schema_hash,
            }
        )
    manifest = metadata / "review_dataset_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    created_at = datetime.now(timezone.utc).isoformat()
    sample_ids = [row["sample_id"] for row in rows]
    # A new model for a product the line already runs replaces its detector
    # only; the training side keeps these rules (a new product has none yet).
    rules = (
        resolve_production_rules(
            models_dir=Path(inference_models_dir),
            station_data_dir=Path(inference_station_data_dir),
            product=job.product,
            area=job.area,
        )
        if job.existing_product
        else None
    )
    payload = {
        "schema_version": 7,
        "job_kind": JOB_KIND_NEW_MODEL,
        "job_id": job.job_id,
        "created_at": created_at,
        "data_root": str(job.data_root),
        "status_path": str(job.status_path),
        "inference_models_dir": str(Path(inference_models_dir).resolve()),
        "inference_station_data_dir": str(Path(inference_station_data_dir).resolve()),
        "inference_project_root": str(Path(inference_project_root).resolve()),
        "ready_count": len(rows),
        "total_ready_count": len(rows),
        "pending_count": 0,
        "training_options": {
            "epochs": int(epochs),
            "augmentations_per_image": int(augmentations_per_image),
            "batch": int(batch),
            "imgsz": int(imgsz),
            "position_training_mode": "auto",
            "position_activation": "preserve",
        },
        "targets": [
            {
                "product": job.product,
                "area": job.area,
                "dataset_root": str(job.dataset_root),
                "ready_count": len(rows),
                "total_ready_count": len(rows),
                "pending_count": 0,
                "sample_ids": sample_ids,
                "pending_sample_ids": [],
                "class_names": list(job.class_names),
                "class_schema_hash": schema_hash,
                "class_contract_required": True,
                **({"station_rules": rules.to_handoff()} if rules is not None else {}),
            }
        ],
    }
    # The same status record the retraining exporter starts a job with; the
    # training side takes it over from here.
    _write_json_atomic(
        job.status_path,
        {
            "schema_version": 1,
            "state": "queued",
            "message": "已排入新模型訓練",
            "updated_at": created_at,
            "job_id": job.job_id,
            "created_at": created_at,
            "product": job.product,
            "area": job.area,
            "ready_count": len(rows),
            "pending_count": 0,
            "progress": 0,
        },
    )
    # Written last: its presence is what marks the job as submitted.
    _write_json_atomic(job.handoff_path, payload)
    return job.handoff_path


# -- the brightness the camera photos were taken at --------------------------------

STATION_CALIBRATION_KEY = "station_calibration"


def station_calibration(job: NewModelJob) -> dict[str, float] | None:
    """The target, band, exposure and gain the job's camera photos were taken at."""
    try:
        payload = json.loads(job.record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    value = payload.get(STATION_CALIBRATION_KEY)
    return dict(value) if isinstance(value, dict) else None


def record_station_calibration(
    job: NewModelJob,
    *,
    target_luma: float,
    tolerance: float,
    exposure_time: float,
    gain: float,
) -> None:
    """Keep the brightness the job's camera photos were taken at.

    The first camera session fixes the target; a later one must use the same,
    or one product's photos would sit at two brightnesses. The exposure is the
    latest session's: the light moves, the target does not.
    """
    if job.submitted:
        raise NewModelJobError("已送出訓練的工作不能再改拍照亮度")
    payload = json.loads(job.record_path.read_text(encoding="utf-8"))
    current = payload.get(STATION_CALIBRATION_KEY)
    if isinstance(current, dict) and (
        float(current["target_luma"]) != float(target_luma) or float(current["tolerance"]) != float(tolerance)
    ):
        raise NewModelJobError(
            f"這個工作的照片是在目標亮度 {float(current['target_luma']):g} 拍的，不能改成 {float(target_luma):g}"
        )
    payload[STATION_CALIBRATION_KEY] = {
        "target_luma": float(target_luma),
        "tolerance": float(tolerance),
        "exposure_time": float(exposure_time),
        "gain": float(gain),
    }
    _write_json_atomic(job.record_path, payload)


def apply_station_calibration(job: NewModelJob, models_dir: str | Path) -> Path | None:
    """Give a newly deployed product the brightness its photos were taken at.

    Without it the product's first line start holds the line until an
    engineer records a target, and any target they pick other than the
    photos' trains at one brightness and inspects at another. Only a new
    product, and only into a config that has no target yet: a recorded target
    was set by a person (or by an earlier call) and is never overwritten.
    Deployments keep it afterwards, as a station-local field.

    Returns:
        The config written, or ``None`` when there was nothing to do.
    """
    calibration = station_calibration(job)
    if job.existing_product or calibration is None:
        return None
    config_path = Path(models_dir) / job.product / job.area / "yolo" / "config.yaml"
    if not config_path.is_file():
        return None
    current = load_model_config(config_path).get("calibration")
    if isinstance(current, dict) and current.get("target_luma") is not None:
        return None
    save_calibration_settings(
        config_path,
        exposure_time=calibration["exposure_time"],
        gain=calibration["gain"],
        target_luma=calibration["target_luma"],
        tolerance=calibration["tolerance"],
    )
    return config_path


def apply_new_product_position_disabled(job: NewModelJob, models_dir: str | Path) -> Path | None:
    """Record that a newly deployed product's position check is off.

    Its first deployment carries no ``position_config``, and a retrain in the
    default YOLO-only mode needs the station's position check explicitly
    disabled, so without this the product's first retrain is refused before
    training. Only a new product, and only into a config that has no position
    setting for its area: one that is there was set by a person or a position
    calibration and is never overwritten.

    Returns:
        The config written, or ``None`` when there was nothing to do.
    """
    if job.existing_product:
        return None
    config_path = Path(models_dir) / job.product / job.area / "yolo" / "config.yaml"
    if not config_path.is_file():
        return None
    position = load_model_config(config_path).get("position_config")
    product_scope = position.get(job.product) if isinstance(position, dict) else None
    if isinstance(product_scope, dict) and job.area in product_scope:
        return None
    update_model_config(config_path, {"position_check_enabled": False}, product=job.product, area=job.area)
    return config_path


# -- helpers ----------------------------------------------------------------------


def _new_job_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"nm-{timestamp}-{uuid.uuid4().hex[:8]}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
