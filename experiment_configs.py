from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


NOISE_LABEL = 0
DEFAULT_SEQUENCE_LENGTH = 400
DEFAULT_MIXED_SAMPLES = 200
DEFAULT_CONDITION_SAMPLES = 100


@dataclass(frozen=True)
class RadarMode:
    pw_range_us: tuple[float, float]
    pw_pattern: str
    rf_range_mhz: tuple[float, float]
    rf_pattern: str
    pri_range_us: tuple[float, float]
    pri_pattern: str
    pa_range_dbm: tuple[float, float]
    doa_range_deg: tuple[float, float]
    dwell_repeats: int = 8


@dataclass(frozen=True)
class TargetSpec:
    label: int
    modes: tuple[RadarMode, ...]


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    description: str
    targets: tuple[TargetSpec, ...]
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    mixed_samples: int = DEFAULT_MIXED_SAMPLES
    condition_samples: int = DEFAULT_CONDITION_SAMPLES
    paper_table_status: str = "recovered_from_pdf_tables"
    notes: tuple[str, ...] = ()

    @property
    def num_signal_classes(self) -> int:
        return len(self.targets)

    @property
    def num_classes(self) -> int:
        return len(self.targets) + 1

    @property
    def signal_labels(self) -> tuple[int, ...]:
        return tuple(target.label for target in self.targets)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["num_signal_classes"] = self.num_signal_classes
        payload["num_classes"] = self.num_classes
        payload["noise_label"] = NOISE_LABEL
        return payload


def _rng(low: float, high: float | None = None) -> tuple[float, float]:
    if high is None:
        high = low
    return (float(low), float(high))


DEFAULT_EXPERIMENTS: dict[str, ExperimentSpec] = {
    "experiment_1": ExperimentSpec(
        name="experiment_1",
        description="Single-function radar sorting without homotypic emitters.",
        targets=(
            TargetSpec(
                label=1,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(200),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(8000, 8400),
                        rf_pattern="agile",
                        pri_range_us=_rng(500),
                        pri_pattern="fixed",
                        pa_range_dbm=_rng(-35, -30),
                        doa_range_deg=_rng(35, 38),
                    ),
                ),
            ),
            TargetSpec(
                label=2,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(190, 210),
                        pw_pattern="agile",
                        rf_range_mhz=_rng(8300, 8500),
                        rf_pattern="stagger",
                        pri_range_us=_rng(400, 600),
                        pri_pattern="d&s",
                        pa_range_dbm=_rng(-40, -32),
                        doa_range_deg=_rng(36, 39),
                    ),
                ),
            ),
            TargetSpec(
                label=3,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(100),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(9000),
                        rf_pattern="fixed",
                        pri_range_us=_rng(650, 750),
                        pri_pattern="stagger",
                        pa_range_dbm=_rng(-45, -36),
                        doa_range_deg=_rng(37, 40),
                    ),
                ),
            ),
        ),
        notes=(
            "Matches Table II in the paper.",
            "Noise pulses are class 0, following the table layout.",
        ),
    ),
    "experiment_2": ExperimentSpec(
        name="experiment_2",
        description="Single-function radar sorting with homotypic emitters 1 and 3.",
        targets=(
            TargetSpec(
                label=1,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(200),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(8000, 8400),
                        rf_pattern="agile",
                        pri_range_us=_rng(500),
                        pri_pattern="fixed",
                        pa_range_dbm=_rng(-35, -30),
                        doa_range_deg=_rng(35, 38),
                    ),
                ),
            ),
            TargetSpec(
                label=2,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(190, 210),
                        pw_pattern="agile",
                        rf_range_mhz=_rng(8300, 8500),
                        rf_pattern="stagger",
                        pri_range_us=_rng(400, 600),
                        pri_pattern="d&s",
                        pa_range_dbm=_rng(-40, -32),
                        doa_range_deg=_rng(36, 39),
                    ),
                ),
            ),
            TargetSpec(
                label=3,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(200),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(8000, 8400),
                        rf_pattern="agile",
                        pri_range_us=_rng(500),
                        pri_pattern="fixed",
                        pa_range_dbm=_rng(-39, -36),
                        doa_range_deg=_rng(39, 42),
                    ),
                ),
            ),
            TargetSpec(
                label=4,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(100),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(9000),
                        rf_pattern="fixed",
                        pri_range_us=_rng(650, 750),
                        pri_pattern="stagger",
                        pa_range_dbm=_rng(-45, -36),
                        doa_range_deg=_rng(37, 40),
                    ),
                ),
            ),
        ),
        notes=("Matches Table III in the paper.",),
    ),
    "experiment_3": ExperimentSpec(
        name="experiment_3",
        description="Multifunction radar sorting with targets 2 and 4 switching modes.",
        targets=(
            TargetSpec(
                label=1,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(200),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(8000, 8400),
                        rf_pattern="agile",
                        pri_range_us=_rng(500, 1000),
                        pri_pattern="d&s",
                        pa_range_dbm=_rng(-35, -30),
                        doa_range_deg=_rng(35, 38),
                    ),
                ),
            ),
            TargetSpec(
                label=2,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(120),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(8500, 8700),
                        rf_pattern="stagger",
                        pri_range_us=_rng(500, 600),
                        pri_pattern="d&s",
                        pa_range_dbm=_rng(-40, -32),
                        doa_range_deg=_rng(36, 39),
                    ),
                    RadarMode(
                        pw_range_us=_rng(130, 150),
                        pw_pattern="stagger",
                        rf_range_mhz=_rng(8800, 9100),
                        rf_pattern="agile",
                        pri_range_us=_rng(600, 700),
                        pri_pattern="stagger",
                        pa_range_dbm=_rng(-45, -36),
                        doa_range_deg=_rng(36, 39),
                    ),
                ),
            ),
            TargetSpec(
                label=3,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(100),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(9000, 9200),
                        rf_pattern="stagger",
                        pri_range_us=_rng(700),
                        pri_pattern="fixed",
                        pa_range_dbm=_rng(-38, -33),
                        doa_range_deg=_rng(37, 40),
                    ),
                ),
            ),
            TargetSpec(
                label=4,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(160, 180),
                        pw_pattern="stagger",
                        rf_range_mhz=_rng(9400),
                        rf_pattern="fixed",
                        pri_range_us=_rng(800, 900),
                        pri_pattern="stagger",
                        pa_range_dbm=_rng(-37, -32),
                        doa_range_deg=_rng(38, 41),
                    ),
                    RadarMode(
                        pw_range_us=_rng(180, 200),
                        pw_pattern="agile",
                        rf_range_mhz=_rng(9600, 9800),
                        rf_pattern="stagger",
                        pri_range_us=_rng(1000),
                        pri_pattern="fixed",
                        pa_range_dbm=_rng(-34, -28),
                        doa_range_deg=_rng(38, 41),
                    ),
                ),
            ),
        ),
        notes=("Matches Table IV in the paper.",),
    ),
    "experiment_4": ExperimentSpec(
        name="experiment_4",
        description="Single-function radar sorting under jittered PRI conditions.",
        targets=(
            TargetSpec(
                label=1,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(200),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(8000, 8400),
                        rf_pattern="agile",
                        pri_range_us=_rng(500),
                        pri_pattern="fixed",
                        pa_range_dbm=_rng(-35, -30),
                        doa_range_deg=_rng(35, 38),
                    ),
                ),
            ),
            TargetSpec(
                label=2,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(190, 210),
                        pw_pattern="agile",
                        rf_range_mhz=_rng(8300, 8500),
                        rf_pattern="stagger",
                        pri_range_us=_rng(450, 550),
                        pri_pattern="jittered",
                        pa_range_dbm=_rng(-40, -32),
                        doa_range_deg=_rng(36, 39),
                    ),
                ),
            ),
            TargetSpec(
                label=3,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(100),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(9000),
                        rf_pattern="fixed",
                        pri_range_us=_rng(650, 750),
                        pri_pattern="stagger",
                        pa_range_dbm=_rng(-45, -36),
                        doa_range_deg=_rng(37, 40),
                    ),
                ),
            ),
            TargetSpec(
                label=4,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(160, 180),
                        pw_pattern="stagger",
                        rf_range_mhz=_rng(9600, 9800),
                        rf_pattern="stagger",
                        pri_range_us=_rng(800, 900),
                        pri_pattern="d&s",
                        pa_range_dbm=_rng(-37, -32),
                        doa_range_deg=_rng(38, 41),
                    ),
                ),
            ),
        ),
        notes=("Matches Table V in the paper.",),
    ),
    "experiment_5": ExperimentSpec(
        name="experiment_5",
        description="Multifunction radar sorting under jittered PRI conditions.",
        targets=(
            TargetSpec(
                label=1,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(200),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(8000, 8400),
                        rf_pattern="agile",
                        pri_range_us=_rng(500, 1000),
                        pri_pattern="d&s",
                        pa_range_dbm=_rng(-35, -30),
                        doa_range_deg=_rng(35, 38),
                    ),
                ),
            ),
            TargetSpec(
                label=2,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(90, 110),
                        pw_pattern="agile",
                        rf_range_mhz=_rng(8300, 8500),
                        rf_pattern="stagger",
                        pri_range_us=_rng(450, 550),
                        pri_pattern="jittered",
                        pa_range_dbm=_rng(-39, -32),
                        doa_range_deg=_rng(36, 39),
                    ),
                    RadarMode(
                        pw_range_us=_rng(120),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(8500, 8700),
                        rf_pattern="stagger",
                        pri_range_us=_rng(500, 600),
                        pri_pattern="d&s",
                        pa_range_dbm=_rng(-40, -32),
                        doa_range_deg=_rng(36, 39),
                    ),
                    RadarMode(
                        pw_range_us=_rng(130, 150),
                        pw_pattern="stagger",
                        rf_range_mhz=_rng(8800, 9100),
                        rf_pattern="agile",
                        pri_range_us=_rng(600, 700),
                        pri_pattern="stagger",
                        pa_range_dbm=_rng(-45, -36),
                        doa_range_deg=_rng(36, 39),
                    ),
                ),
            ),
            TargetSpec(
                label=3,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(100),
                        pw_pattern="fixed",
                        rf_range_mhz=_rng(9000, 9200),
                        rf_pattern="stagger",
                        pri_range_us=_rng(700),
                        pri_pattern="fixed",
                        pa_range_dbm=_rng(-38, -33),
                        doa_range_deg=_rng(37, 40),
                    ),
                ),
            ),
            TargetSpec(
                label=4,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(190, 210),
                        pw_pattern="agile",
                        rf_range_mhz=_rng(9000),
                        rf_pattern="fixed",
                        pri_range_us=_rng(650, 750),
                        pri_pattern="jittered",
                        pa_range_dbm=_rng(-43, -39),
                        doa_range_deg=_rng(40, 43),
                    ),
                ),
            ),
            TargetSpec(
                label=5,
                modes=(
                    RadarMode(
                        pw_range_us=_rng(140, 160),
                        pw_pattern="agile",
                        rf_range_mhz=_rng(9200, 9400),
                        rf_pattern="agile",
                        pri_range_us=_rng(700, 800),
                        pri_pattern="jittered",
                        pa_range_dbm=_rng(-34, -29),
                        doa_range_deg=_rng(38, 41),
                    ),
                    RadarMode(
                        pw_range_us=_rng(160, 180),
                        pw_pattern="stagger",
                        rf_range_mhz=_rng(9400),
                        rf_pattern="fixed",
                        pri_range_us=_rng(800, 900),
                        pri_pattern="stagger",
                        pa_range_dbm=_rng(-37, -32),
                        doa_range_deg=_rng(38, 41),
                    ),
                    RadarMode(
                        pw_range_us=_rng(180, 200),
                        pw_pattern="agile",
                        rf_range_mhz=_rng(9600, 9800),
                        rf_pattern="stagger",
                        pri_range_us=_rng(1000),
                        pri_pattern="fixed",
                        pa_range_dbm=_rng(-34, -28),
                        doa_range_deg=_rng(38, 41),
                    ),
                ),
            ),
        ),
        notes=("Matches Table VI in the paper.",),
    ),
}


def get_experiment(name: str) -> ExperimentSpec:
    try:
        return DEFAULT_EXPERIMENTS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown experiment {name!r}") from exc
