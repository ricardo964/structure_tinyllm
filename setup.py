from pathlib import Path
from setuptools import find_packages, setup

setup(
    name="structure-tinyllm",
    version="0.1.0",
    description="Token-by-token generation with small LLMs, optionally constrained to a JSON schema.",
    long_description=(Path(__file__).parent / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["structure_tinyllm", "structure_tinyllm.*"]),
    # PEP 695 generics (def get_json[T: BaseModel]) require 3.12+
    python_requires=">=3.12",
    install_requires=[
        "torch",
        "transformers",
        "llguidance",
        "pydantic>=2",
        "pillow",
    ],
    extras_require={"test": ["pytest"]},
)
