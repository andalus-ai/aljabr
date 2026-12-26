#!/usr/bin/env python3
"""Inventory generated Maven POMs without publishing or modifying repositories.

Run after: ./gradlew -PaljabrVersion=0.1.0-alpha.1 generatePomFileForMavenJavaPublication
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

NS = {"m": "http://maven.apache.org/POM/4.0.0"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--expected-version")
    args = parser.parse_args()
    poms = sorted(args.root.glob("**/build/publications/mavenJava/pom-default.xml"))
    if not poms:
        parser.error("No generated POMs found; generate publications first")
    entries = []
    seen = set()
    errors = []
    for pom in poms:
        root = ET.parse(pom).getroot()

        def value(path):
            return root.findtext(path, default="", namespaces=NS).strip()

        group = value("m:groupId")
        artifact = value("m:artifactId")
        version = value("m:version")
        coordinate = (group, artifact, version)
        if not all(coordinate):
            errors.append(f"{pom}: incomplete coordinates")
        if coordinate in seen:
            errors.append(f"{pom}: duplicate coordinates {coordinate}")
        seen.add(coordinate)
        if args.expected_version and version != args.expected_version:
            errors.append(f"{pom}: expected {args.expected_version}, found {version}")
        dependencies = []
        for dep in root.findall("m:dependencies/m:dependency", NS):
            dependencies.append({
                key: dep.findtext("m:" + key, default="", namespaces=NS)
                for key in ("groupId", "artifactId", "version", "scope", "optional")
            })
        entries.append({
            "pom": str(pom),
            "groupId": group,
            "artifactId": artifact,
            "version": version,
            "url": value("m:url"),
            "dependencies": dependencies,
        })
    print(json.dumps({"publications": entries, "errors": errors}, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
