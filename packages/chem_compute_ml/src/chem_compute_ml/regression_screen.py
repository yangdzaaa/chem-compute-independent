"""Validate per-composition screening of unseen candidates against aligned references."""

from collections import Counter, defaultdict

from pydantic import Field, model_validator

from chem_compute_ml.candidate_eligibility import ExactIdentifier
from chem_compute_ml.grouped_regression import LabelEvidence, _Record, _strata
from chem_compute_ml.matrix_regression import candidate_metadata_matches, digest
from chem_compute_ml.split_calibration import components


class ScreenRow(_Record):
    sample_id: ExactIdentifier
    task_id: ExactIdentifier
    source_sha256: str = Field(pattern="^[a-fA-F0-9]{64}$")
    material_id: ExactIdentifier
    parent_id: ExactIdentifier
    rotation_group: ExactIdentifier
    comparison_group: ExactIdentifier
    composition: str
    species: str
    element: str
    settings_hash: str
    reference: str
    stratum: str | None = None
    valid: bool | None = None
    dft_ev: float | None = None
    converged: bool | None = None
    inclusion_probability: float | None = Field(default=None, gt=0, le=1)
    label_evidence: LabelEvidence | None = None

    @property
    def split(self):
        return "candidate"


class Draw(_Record):
    seed: int
    rejected_per_stratum: int = Field(ge=2)


class Screen(_Record):
    expected_design_sha256: dict[str, str] | None = None
    rows: list[ScreenRow] = Field(min_length=1)
    k: int = Field(ge=1)
    degeneracy_ev: float = Field(ge=0)
    validity_rule: str
    draw: Draw | None = None

    @model_validator(mode="after")
    def check_group_sizes(self) -> "Screen":
        counts = Counter(row.comparison_group for row in self.rows)
        for name, size in counts.items():
            if self.k > size:
                raise ValueError(f"incomparable_screen_group:{name}")
        return self


def evaluate_screen(request, predictions, provenance, metadata=None):
    from chem_compute_ml.dft_validation import screening

    plan = request.screen
    artifact = request.artifact
    if (
        not artifact.get("label_context")
        or (
            artifact["target"]["unit"] != "eV"
            and artifact["target"]
            != dict(name="delta_e_ev", unit="eV/cell", source="vasp.final_energy.v1")
        )
        or not artifact.get("identity_bound")
        or not provenance
    ):
        raise ValueError("screen_requires_bound_eV_labels_and_verified_matrix")
    if any(
        str(v).strip().lower() in {"", "unknown", "?", "none", "n/a"}
        for v in artifact["label_context"].values()
    ):
        raise ValueError("unknown_label_context")
    lookup = {p["sample_id"]: p for p in predictions}
    sources = {s["id"]: s for s in provenance}
    if len(plan.rows) != len(lookup) or {r.sample_id for r in plan.rows} != lookup.keys():
        raise ValueError("screen_candidate_set_mismatch")
    grouped = defaultdict(list)
    seen = {k: set(v) for k, v in artifact["seen"].items()}
    label_context = artifact.get("label_provenance")
    known_observations = set(artifact.get("label_observation_sha256", []))
    observed = set()
    metadata = metadata or {}
    ids = components(plan.rows, structure_links={
        key: src["structure_sha256"] for key, src in sources.items() if "structure_sha256" in src
    })
    errors = []
    for row, group in zip(plan.rows, ids, strict=True):
        key = row.sample_id
        src = sources[key]
        if (
            src["source_sha256"].lower() != row.source_sha256.lower()
            or src["task_id"] != row.task_id
        ):
            raise ValueError(f"screen_source_mismatch:{key}")
        for field, prior in seen.items():
            value = src.get(field) if field == "structure_sha256" else getattr(row, field)
            if (value.lower() if field == "source_sha256" else value) in prior:
                raise ValueError(f"screen_overlap:{field}:{key}")
        declared = metadata.get(key, {})
        if declared and not candidate_metadata_matches(row.model_dump(), declared):
            raise ValueError(f"screen_candidate_metadata_mismatch:{key}")
        if artifact["label_context"] != dict(
            reference=row.reference, settings_hash=row.settings_hash
        ):
            raise ValueError(f"screen_label_context_mismatch:{key}")
        if (row.valid is not None or row.dft_ev is not None) and row.converged is not True:
            raise ValueError(f"screen_reference_not_converged:{key}")
        evidence = row.label_evidence
        if row.dft_ev is not None and label_context and evidence is None:
            raise ValueError(f"screen_missing_label_evidence:{key}")
        if evidence:
            if row.dft_ev is None or evidence.kind not in {"dft", "electronic_structure"} or (
                evidence.unit != artifact["target"]["unit"]
                or (label_context and evidence.method != label_context["method"])
            ):
                raise ValueError(f"screen_label_evidence_mismatch:{key}")
            observation = digest([evidence.artifact_sha256, evidence.observation_id])
            if observation in known_observations or observation in observed:
                raise ValueError(f"screen_label_observation_reused:{key}")
            observed.add(observation)
        pred = lookup[key]
        if row.valid and row.dft_ev is not None:
            errors.append(
                dict(
                    **pred,
                    element=row.element,
                    species=row.species,
                    group=group,
                    label=row.dft_ev,
                    baseline_prediction=artifact["training_median"],
                )
            )
        grouped[row.comparison_group].append((row, group, pred))
    reports = []
    if plan.expected_design_sha256 is not None and set(plan.expected_design_sha256) != set(grouped):
        raise ValueError("screening_group_drift")
    for name, items in sorted(grouped.items()):
        if len({(r.composition, r.element, r.species) for r, _, _ in items}) != 1:
            raise ValueError(f"incomparable_screen_group:{name}")
        bound = sorted(p["prediction"] for _, _, p in items)[plan.k - 1] + plan.degeneracy_ev
        candidates = []
        for row, _group, pred in items:
            kept = pred["prediction"] <= bound
            pred.update(comparison_group=name, kept=kept)
            candidate = dict(
                candidate_id=row.sample_id,
                source_sha256=row.source_sha256,
                ml_ev=pred["prediction"],
                kept=kept,
                valid=row.valid,
                dft_ev=row.dft_ev,
                stratum=row.stratum,
            )
            if row.inclusion_probability is not None:
                candidate["inclusion_probability"] = row.inclusion_probability
            candidates.append(candidate)
        options = dict(
            validity_rule=plan.validity_rule,
            k=plan.k,
            degeneracy_ev=plan.degeneracy_ev,
            composition=items[0][0].composition,
            model_version=request.expected_sha256,
            dft_settings_hash=artifact["label_context"]["settings_hash"],
            candidates=candidates,
        )
        if plan.draw or any("inclusion_probability" in r for r in candidates):
            options["sampling"] = "stratified_srswor"
        if plan.draw:
            options["draw"] = plan.draw.model_dump()
        if plan.expected_design_sha256 is not None:
            options["expected_design_sha256"] = plan.expected_design_sha256[name]
        report = screening(options)
        if report["status"] == "insufficient_evidence" and not report["limitations"]:
            report["limitations"].append("no_valid_sample_support")
        reports.append(
            dict(
                report,
                comparison_group=name,
                independent_groups=len({g for _, g, _ in items}),
                validated_groups=len({g for r, g, _ in items if r.valid is not None}),
                unresolved_ids=[r.sample_id for r, _, _ in items if r.converged is False],
                kept_ids=sorted(c["candidate_id"] for c in candidates if c["kept"]),
                cutoff_ev=bound,
            )
        )
    return dict(
        screens=reports,
        observed_strata=_strata(errors),
        generalization_verified=False,
        scope="Lower predicted energy first. Subgroup errors use observed valid references only. Screening rates are candidate-level.",
    )
