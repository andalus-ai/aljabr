#!/usr/bin/env bash
# Publish to an isolated temporary Maven local repository, then resolve from
# a standalone Gradle build. No remote publication or source substitution.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
version="${1:-0.1.0-alpha.1}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
repo="$work/maven"
mkdir -p "$repo" "$work/consumer"

cd "$root"
./gradlew --no-daemon "-Dmaven.repo.local=$repo" "-PaljabrVersion=$version" publishToMavenLocal

cat > "$work/consumer/settings.gradle.kts" <<'EOF'
rootProject.name = "aljabr-consumer-smoke"
EOF
cat > "$work/consumer/build.gradle.kts" <<'EOF'
plugins { java }
java { toolchain { languageVersion.set(JavaLanguageVersion.of(25)) } }
repositories {
    maven { url = uri(providers.gradleProperty("smokeRepo").get()) }
    mavenCentral()
    google()
}
val aljabrVersion = providers.gradleProperty("aljabrVersion").get()
dependencies {
    implementation("tech.kayys.aljabr:aljabr-tensor:$aljabrVersion")
    implementation("tech.kayys.aljabr:aljabr-backend-cpu:$aljabrVersion")
}
tasks.register("verifyConsumer") {
    doLast {
        val artifacts = configurations.runtimeClasspath.get().resolvedConfiguration.resolvedArtifacts
        val aljabr = artifacts.filter { it.moduleVersion.id.group == "tech.kayys.aljabr" }
        check(aljabr.any { it.name == "aljabr-tensor" })
        check(aljabr.any { it.name == "aljabr-backend-cpu" })
        check(aljabr.all { it.moduleVersion.id.version == aljabrVersion })
        println("Resolved Aljabr artifacts: " + aljabr.joinToString { it.moduleVersion.id.toString() })
    }
}
EOF
"$root/gradlew" --no-daemon -p "$work/consumer" \
    "-PsmokeRepo=$repo" "-PaljabrVersion=$version" verifyConsumer
