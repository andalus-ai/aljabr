#!/usr/bin/env bash
# Resolve and execute against artifacts already published to GitHub Packages.
# Unlike consumer-smoke-test.sh, this does not build or publish Aljabr sources.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
version="${1:-0.2.0-alpha.2}"
export ALJABR_MAVEN_REPOSITORY_URL="${ALJABR_MAVEN_REPOSITORY_URL:-https://maven.pkg.github.com/${GITHUB_REPOSITORY:-andalus-ai/aljabr}}"
if [[ -z "${GITHUB_ACTOR:-}" || -z "${GITHUB_TOKEN:-}" ]]; then
  cat >&2 <<'EOF'
GitHub Packages credentials are required.
Set GITHUB_ACTOR to a GitHub username and GITHUB_TOKEN to a token with read:packages.
Do not pass the token as a command-line argument.
EOF
  exit 2
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/consumer/src/main/java"

cat > "$work/consumer/settings.gradle.kts" <<'EOF'
rootProject.name = "aljabr-published-consumer-smoke"
EOF

cat > "$work/consumer/build.gradle.kts" <<'EOF'
import org.gradle.api.artifacts.component.ModuleComponentIdentifier

plugins {
    java
}

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(25))
    }
}

val aljabrVersion = providers.gradleProperty("aljabrVersion").get()
val githubPackagesUrl = providers.environmentVariable("ALJABR_MAVEN_REPOSITORY_URL")
    .orElse("https://maven.pkg.github.com/andalus-ai/aljabr").get()
val githubPackagesUser = providers.environmentVariable("GITHUB_ACTOR").get()
val githubPackagesToken = providers.environmentVariable("GITHUB_TOKEN").get()

repositories {
    maven {
        name = "AljabrGitHubPackages"
        url = uri(githubPackagesUrl)
        credentials {
            username = githubPackagesUser
            password = githubPackagesToken
        }
    }
    mavenCentral()
    google()
}

dependencies {
    implementation("tech.kayys.aljabr:aljabr-tensor:$aljabrVersion")
    implementation("tech.kayys.aljabr:aljabr-backend-cpu:$aljabrVersion")
}

tasks.register("verifyPublishedCoordinates") {
    doLast {
        val components = configurations.runtimeClasspath.get()
            .incoming.artifacts.artifacts
            .mapNotNull { it.id as? ModuleComponentIdentifier }
        val aljabr = components.filter { it.group == "tech.kayys.aljabr" }
        val required = setOf("aljabr-tensor", "aljabr-backend-cpu")
        val resolved = aljabr.map { it.module }.toSet()

        check(resolved.containsAll(required)) {
            "Missing published Aljabr modules. Expected $required, resolved $resolved"
        }
        check(aljabr.all { it.version == aljabrVersion }) {
            "Expected all Aljabr modules at $aljabrVersion, resolved: " +
                aljabr.joinToString { "${it.module}:${it.version}" }
        }
        println("Resolved published Aljabr modules:")
        aljabr.sortedBy { it.module }.forEach {
            println("  ${it.group}:${it.module}:${it.version}")
        }
    }
}

tasks.register<JavaExec>("runPublishedConsumer") {
    dependsOn(tasks.named("classes"))
    classpath = sourceSets.main.get().runtimeClasspath
    mainClass.set("PublishedConsumerSmoke")
    jvmArgs("--add-modules=jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED")
}
EOF

cat > "$work/consumer/src/main/java/PublishedConsumerSmoke.java" <<'EOF'
import java.util.Arrays;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;

public final class PublishedConsumerSmoke {
    public static void main(String[] args) {
        try (CpuBackend cpu = new CpuBackend();
             Tensor left = Tensor.of(new float[] {1, 2, 3}, cpu, 3);
             Tensor right = Tensor.of(new float[] {4, 5, 6}, cpu, 3);
             Tensor sum = left.add(right)) {
            float[] actual = sum.toFloatArray();
            float[] expected = {5, 7, 9};
            if (!Arrays.equals(actual, expected)) {
                throw new AssertionError("Expected " + Arrays.toString(expected)
                        + " but got " + Arrays.toString(actual));
            }
            System.out.println("Published CPU tensor addition passed: "
                    + Arrays.toString(actual));
        }
    }
}
EOF

"$root/gradlew" --no-daemon -p "$work/consumer" \
  "-PaljabrVersion=$version" \
  verifyPublishedCoordinates runPublishedConsumer
