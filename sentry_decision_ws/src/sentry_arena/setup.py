from glob import glob
from setuptools import setup

setup(
    name="sentry_arena",
    version="5.0.0",
    packages=["sentry_arena"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/sentry_arena"]),
        ("share/sentry_arena", ["package.xml"]),
        ("share/sentry_arena/launch", glob("launch/*.py")),
        ("share/sentry_arena/backend", glob("backend/*.py")),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    zip_safe=True,
    entry_points={"console_scripts": ["arena_adapter = sentry_arena.adapter:main"]},
)
