"""模型无关的跨条件身份审计（CCIA）。

子模块：

- ``protocols``：条件单元、四种混合协议、12 个单元对协议、同录像前后半。
- ``probes``：录像级 / 窗口级、线性 / 非线性、k-shot、C 与 PCA 扫描。
- ``alignment``：位移预算、条件中心化、CORAL、判别方向残差化、身份子空间主角度。
- ``stats``：受试者级配对检验、精确二项检验、Holm、退化预测器、功效。
- ``cache``：读取窗口级特征缓存。
- ``synthetic``：合成注入与协议有效性验证。
- ``report``：产物落盘与一页报告。

本包只依赖 numpy / pandas / scikit-learn，不 import ADFNet 的 ``src/``，
因此可以原样抽出作为论文的代码包。
"""

from . import cache, report  # noqa: F401
from .protocols import (  # noqa: F401
    CELLS,
    CELL_BY_NAME,
    CELL_PROTOCOLS,
    CELL_PROTOCOL_BY_NAME,
    CONDITIONS,
    POOLED_PROTOCOLS,
    POOLED_PROTOCOL_BY_NAME,
    STATES,
    TASKS,
    AxisProtocol,
    Cell,
    CellProtocol,
    cell_counts,
    cell_mask,
    cell_of_row,
    condition_mask,
    half_split_masks,
    protocol_axis,
    protocol_masks,
    protocol_table,
    recording_table_from_windows,
    split_protocol,
    subject_counts,
)
from .probes import (  # noqa: F401
    PROBE_KINDS,
    PROBE_LEVELS,
    ProbeSpec,
    fit_predict,
    metrics_frame,
    predictions_long,
    run_protocol,
    run_recording_probe,
    run_window_probe,
    select_k_windows,
)
from .alignment import (  # noqa: F401
    ALIGNMENTS,
    apply_alignment,
    center_conditions,
    coral_align,
    identity_spread,
    identity_subspace,
    lda_direction,
    mahalanobis_shift,
    principal_angle_cosines,
    residualize,
    shift_budget,
    subspace_angles,
)
from .stats import (  # noqa: F401
    binomial_tail,
    bootstrap_ci,
    chance_test,
    degenerate_summary,
    hodges_lehmann,
    holm,
    min_detectable_effect,
    paired_axis_test,
    paired_test,
    per_subject_scores,
    rank_biserial,
    wilcoxon_signed_rank,
    wilson_ci,
)

__all__ = [name for name in dir() if not name.startswith("_")]
