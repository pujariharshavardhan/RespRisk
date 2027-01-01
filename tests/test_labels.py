"""Label order and maps (build_plan section 1.5). Owner: WP1."""
import pytest

from resprisk.data import labels as L


def test_disease_order_fixed():
    assert L.DISEASE == ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
    assert [L.DISEASE_DISPLAY[k] for k in L.DISEASE] == ["Asthma", "Bronchial", "COPD", "Healthy", "Pneumonia"]
    assert L.NUM_DISEASE == len(L.DISEASE) == 5


def test_risk_smoking_symptoms():
    assert L.RISK == ["low", "moderate", "high"]
    assert [L.RISK_DISPLAY[k] for k in L.RISK] == ["Low", "Moderate", "High"]
    assert L.NUM_RISK == 3
    assert L.SMOKING == ["never", "former", "current"]
    assert L.SYMPTOMS == ["cough", "wheeze", "dyspnoea", "fever", "chest_pain", "sputum"]
    assert (L.NUM_HAND, L.NUM_CLIN) == (70, 13)


def test_folder_map_bijective():
    m = L.ASTHMA_FOLDER_TO_LABEL
    assert set(m) == {"Asthma", "Bronchial", "COPD", "Healthy", "Pneumonia"}
    assert sorted(m.values()) == sorted(L.DISEASE)
    assert len(set(m.values())) == len(m)
    assert all(L.LABEL_TO_ASTHMA_FOLDER[v] == k for k, v in m.items())


def test_index_round_trip():
    for i, k in enumerate(L.DISEASE):
        assert L.label_to_index(k) == i
        assert L.label_to_index(L.DISEASE_DISPLAY[k]) == i
        assert L.index_to_label(i) == k
    for folder, label in L.ASTHMA_FOLDER_TO_LABEL.items():
        assert L.label_to_index(folder) == L.DISEASE.index(label)
    for i, k in enumerate(L.RISK):
        assert L.risk_to_index(k) == L.risk_to_index(L.RISK_DISPLAY[k]) == i
        assert L.index_to_risk(i) == k
    assert L.display("copd") == "COPD" and L.display("high") == "High"
    assert len(L.DISPLAY) == 8


def test_unknown_labels_raise():
    with pytest.raises(ValueError):
        L.label_to_index("urti")
    with pytest.raises(ValueError):
        L.risk_to_index("severe")


def test_lazy_exports_and_unknown_attribute():
    with pytest.raises(AttributeError):
        L.NOT_A_NAME
    for name in ("FEATURE_NAMES", "CLINICAL_NAMES"):
        try:
            names = getattr(L, name)
        except (ImportError, AttributeError):
            continue  # owning WP (WP3 / WP4) not landed yet
        assert len(names) == {"FEATURE_NAMES": 70, "CLINICAL_NAMES": 13}[name]
