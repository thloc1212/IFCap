"""Read native SPICE 1.0 JSON without Nashorn. Run as a single-use JVM worker."""
import os
from pathlib import Path
import sys

from assets import DATA


def main(source, output):
    import jpype
    from jdk4py import JAVA_HOME

    folder = DATA / "evaluation/pycocoevalcap/spice"
    os.environ["JAVA_HOME"] = str(JAVA_HOME)
    jpype.startJVM("-Xmx3G", "-XX:ActiveProcessorCount=4", "-Dfile.encoding=UTF-8",
                   classpath=[str(folder / "spice-1.0.jar"), str(folder / "lib/*")])

    def instance(name):
        # Both constructors in the released JAR have package visibility.
        ctor = jpype.JClass("edu.anu.spice." + name).class_.getDeclaredConstructor()
        ctor.setAccessible(True)
        return ctor.newInstance()

    args = instance("SpiceArguments")
    args.inputPath = str(source)
    args.numThreads = 4
    args.tupleSubsets = args.silent = True
    scorer = instance("SpiceScorer")
    scorer.scoreBatch(args)
    output.write_text(str(scorer.stats.toJSONString()), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
