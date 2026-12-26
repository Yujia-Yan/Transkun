import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# what the commands transkun and transkunEval need, keep in sync with requirements.txt
requirements = [
"numpy",
"torch>=2.0",
"pretty_midi>=0.2.11",
"soxr",
"moduleconf",
"mir_eval",
"scipy",
"tqdm"
]

extraRequirements = {
# transkun.train
"train": [
    "tensorboard",
    "torch_optimizer",
    "sox",
    "audiomentations"
    ],
# transkun.plotDeviation
"plot": [
    "matplotlib",
    "seaborn"
    ],
# the command transkunLive: the microphone and the MIDI output
"live": [
    "sounddevice",
    "python-rtmidi; python_version < '3.13'",
    "pygame-ce; python_version >= '3.13'"
    ],
# transkun.exportOnnx and tools/transcribe_onnx.py
"onnx": [
    "onnx",
    "onnxruntime",
    "onnxscript"
    ],
# tests/ and tools/
"test": [
    "pytest",
    "psutil"
    ]
}


setuptools.setup(
    name="transkun",
    version="2.0.1",
    author="Yujia Yan",
    description='Yet another tool for automatic piano transcription',
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Yujia-Yan/Skipping-The-Frame-Level",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    packages=setuptools.find_packages(),
    package_data={'transkun.pretrained':['*.pt', '*.conf']},
    python_requires=">=3.8",
    entry_points={
        'console_scripts':[
            'transkun = transkun.transcribe:main',
            'transkunLive = transkun.transcribeLive:main',
            'transkunEval = transkun.computeMetrics:main'
        ]
    },
    install_requires=requirements,
    extras_require=extraRequirements,

)
