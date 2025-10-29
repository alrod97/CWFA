import setuptools

setuptools.setup(
    name="CWFA",                     # The name of your package
    version="1.0.1",                 # Package version
    description="Channel Wise Feature Augmentation",
    author="Alberto Gonzalo Rodriguez Salgado, Maying Shen, Philipp Harzig, Peter Mayer, Jose M. Alvarez",
    author_email="",
    packages=setuptools.find_packages(where="src"),
    package_dir={"": "src"},         # Tells setuptools to look for code inside src/
    python_requires=">=3.6",
    install_requires=[

        # Add additional dependencies here
    ],
)

