"""Clearly labelled seed data for CPU-only UI development."""

ARTISTS = (
    "Vincent van Gogh",
    "Pierre-Auguste Renoir",
    "Claude Monet",
    "Salvador Dali",
    "Pablo Picasso",
    "Marc Chagall",
    "Henri Matisse",
    "Camille Pissarro",
    "Rembrandt",
    "Paul Cezanne",
)

FULL_VERIFICATION_ARTISTS = {
    "Vincent van Gogh",
    "Claude Monet",
    "Salvador Dali",
}

EVALUATION_DIMENSIONS = (
    "Target-concept removal",
    "Non-target retention and content preservation",
    "Generation quality",
    "Reference-model similarity",
    "Residual-information proxy",
    "Computational cost",
)


def verification_level(artist: str) -> str:
    return "FULL" if artist in FULL_VERIFICATION_ARTISTS else "PARTIAL"

