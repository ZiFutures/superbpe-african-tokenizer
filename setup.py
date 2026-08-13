from setuptools import setup, find_packages

setup(
    name='superbpe-african',
    version='1.0.0',
    author='Zione Kamtambe',
    description='SuperBPE tokenizer for African languages',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'tokenizers>=0.19.0',
        'transformers>=4.44.0',
        'pydantic>=2.7.0',
    ],
    python_requires='>=3.10',
    entry_points={
        'console_scripts': [
            'superbpe-tokenize=superbpe.cli:tokenize',
            'superbpe-evaluate=superbpe.cli:evaluate',
        ]
    }
)
