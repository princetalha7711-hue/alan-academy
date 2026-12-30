#!/usr/bin/env python3
"""Build only the ML Engineering course into the app's full-lesson pages.

Thin wrapper over tools/build_python_spark.py (the shared builder for the
server-bank courses: Python, Apache Spark, ML Engineering), so rebuilding
MLE never touches the Python/Spark files or their preview/courses.json
entries. Source: ~/workspace/courses/ml-engineering. Output:
preview/mle-*.html + -data.js (52 lessons: placement mle-start, 40 topics
mle-m<M>-t<T>, 10 module ends mle-m<M>-end, mle-glossary),
preview/mle/m<M>/*.svg figures, preview/mle/img/*.svg quiz pictures, and
the "mle" entry of preview/courses.json. Bank ids only; answers stay in
the encrypted server banks (api/course.js).

Usage: python3 tools/build_mle.py [preview-dir]   (needs: pip install markdown)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_python_spark

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(build_python_spark.ROOT, "preview")
    build_python_spark.main([out, "mle"])
