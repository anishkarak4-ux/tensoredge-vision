from setuptools import setup, find_packages

setup(
    name="tensoredge-vision",
    version="1.0.0",
    author="Anish Karak",
    description="High-Throughput Edge Visual Defect & Anomaly Segmentation Engine with Subclassed XLA Architectures",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "tensorflow>=2.16.0",
        "numpy>=1.26.0",
        "fastapi>=0.110.0",
        "uvicorn>=0.28.0",
        "pydantic>=2.6.0",
        "pillow>=10.2.0",
        "opencv-python-headless>=4.9.0",
        "scikit-learn>=1.4.0",
        "matplotlib>=3.8.0",
        "pyyaml>=6.0.0",
        "psutil>=5.9.0",
    ],
)
