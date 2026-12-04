"""Radiology text concepts for BiomedCLIP zero-shot scoring.

Each concept is a contrastive pair: descriptions of the finding (positive) vs its usual opposite
(negative). CLIP models handle negation poorly, so the negative side describes the alternative
appearance instead of "no X". The score is mean cos(image, positive) - mean cos(image, negative),
averaged over prompt templates, scaled by the model's logit scale.
"""

TEMPLATES = [
    "a chest CT image of a lung tumor with {}",
    "axial CT scan showing a pulmonary nodule with {}",
    "CT of non-small cell lung cancer with {}",
    "{} on lung CT",
]

# The single-prompt ablation uses only the first template and the first phrase of each side.
CONCEPTS: dict[str, dict[str, list[str]]] = {
    "spiculation": {
        "pos": ["spiculated margins", "spiculation", "radiating strands from the margin"],
        "neg": ["smooth well-defined margins", "sharply circumscribed smooth border"],
    },
    "ground_glass": {
        "pos": ["ground-glass opacity", "a subsolid part-solid component", "hazy ground glass attenuation"],
        "neg": ["completely solid soft-tissue attenuation", "a dense solid nodule"],
    },
    "lobulation": {
        "pos": ["lobulated margins", "a lobulated contour"],
        "neg": ["a round smooth contour", "an oval smooth outline"],
    },
    "irregular_shape": {
        "pos": ["an irregular shape", "an irregular margin"],
        "neg": ["a round shape", "a spherical shape"],
    },
    "cavitation": {
        "pos": ["cavitation", "a central cavity with air"],
        "neg": ["homogeneous solid internal attenuation", "a solid center"],
    },
    "calcification": {
        "pos": ["calcification", "calcified foci"],
        "neg": ["soft-tissue attenuation without calcium", "uniform soft tissue density"],
    },
    "air_bronchogram": {
        "pos": ["air bronchogram", "air-filled bronchi inside the lesion"],
        "neg": ["homogeneous solid opacity", "uniform solid opacity"],
    },
    "necrosis_heterogeneity": {
        "pos": ["heterogeneous attenuation with necrosis", "central necrosis"],
        "neg": ["homogeneous attenuation", "uniform enhancement"],
    },
    "pleural_contact": {
        "pos": ["pleural retraction and pleural tag", "tumor abutting the pleura"],
        "neg": ["a nodule surrounded by lung parenchyma", "a central nodule away from the pleura"],
    },
    "vascular_convergence": {
        "pos": ["vascular convergence", "vessels converging toward the lesion"],
        "neg": ["no vessels near the lesion", "isolated nodule in clear lung"],
    },
    "emphysema": {
        "pos": ["surrounding emphysema", "background centrilobular emphysema"],
        "neg": ["normal surrounding lung parenchyma", "healthy lung background"],
    },
    "large_mass": {
        "pos": ["a large lung mass", "a bulky tumor"],
        "neg": ["a small lung nodule", "a tiny nodule"],
    },
    "malignancy": {
        "pos": ["an aggressive malignant lung cancer", "an invasive malignant tumor"],
        "neg": ["a benign lung nodule", "an indolent benign lesion"],
    },
}


def prompts(concept: str, side: str, single: bool = False) -> list[str]:
    phrases = CONCEPTS[concept][side]
    if single:
        return [TEMPLATES[0].format(phrases[0])]
    return [t.format(p) for t in TEMPLATES for p in phrases]
