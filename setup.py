"""Python setup.py for ml_backend package"""
import io
import os
from setuptools import find_packages, setup


def read(*paths, **kwargs):
    """Read the contents of a text file safely.
    >>> read("ml_backend", "VERSION")
    '0.1.0'
    >>> read("README.md")
    ...
    """

    content = ""
    with io.open(
        os.path.join(os.path.dirname(__file__), *paths),
        encoding=kwargs.get("encoding", "utf8"),
    ) as open_file:
        content = open_file.read().strip()
    return content


def read_requirements(path):
    return [
        line.strip()
        for line in read(path).split("\n")
        if not line.startswith(('"', "#", "-", "git+"))
    ]


setup(
    name="robosim",
    version=0.1,
    description="robosim forsee robotics",
    url="https://github.com/magic-visual-plus/robosim",
    long_description=read("README.md"),
    long_description_content_type="text/markdown",
    author="forsee robotics",
    package_data={'': ['**/*.yaml', '**/*.yml', '**/*.tpl', '**/*.pyd']},
    packages=find_packages(exclude=["tests", ".github"]),
    # install_requires=read_requirements("requirements.txt"),
    # TODO enable 
    install_requires = [],
    entry_points={
    },
    extras_require={"test": read_requirements("requirements-test.txt")},
)