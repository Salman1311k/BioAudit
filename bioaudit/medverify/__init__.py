# MedVerify v1.0 scientific modules package
# Place this file at: medverify-platform/medverify/__init__.py
#
# This file is required to prevent a Python circular-import / double-module-
# registration bug.  Without it, when sys.path contains medverify/ and Python
# finds distribution_registry.py through two different path entries, it creates
# two separate module objects for the same file.  Imports between domain_shift
# and distribution_registry then see mismatched types and raise:
#   "cannot import name 'X' from partially initialized module 'distribution_registry'"
#
# With __init__.py present, Python treats medverify/ as a proper package and
# guarantees each module is loaded exactly once.
