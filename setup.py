from setuptools import setup, find_packages

setup(
    name='superbpe-african',
    version='0.2.0',
    author='Zione Kamtambe',
    description='SuperBPE tokenizer for African languages (ZiFutures)',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'tokenizers>=0.19.0',
        'datasets',
        'datasketch',
        'pydantic>=2.7.0',
        'pyyaml',
        'requests',
        'langdetect',
    ],
    extras_require={
        # compare against tokenizers used by big commercial AI models
        'compare': ['tiktoken'],
    },
    python_requires='>=3.10',
)
