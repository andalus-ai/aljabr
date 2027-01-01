plugins {
    `java-library`
    `maven-publish`
}

group = "tech.kayys.aljabr"
java { toolchain { languageVersion.set(JavaLanguageVersion.of(25)) } }

repositories { mavenCentral(); mavenLocal() }

dependencies {
    implementation(project(":spi:aljabr-spi-model"))
    api(project(":models:aljabr-model-qwen"))
    implementation(project(":spi:aljabr-spi-tokenizer"))
    implementation(project(":plugins:ml:aljabr-nn"))
    implementation(project(":plugins:ml:aljabr-numerics"))
    implementation(project(":engine:audio:aljabr-audio-encoder"))
    // Reuse Whisper-compatible PCM and log-Mel DSP; no Qwen-specific DSP fork.
    implementation(project(":models:aljabr-model-whisper"))
    implementation("jakarta.enterprise:jakarta.enterprise.cdi-api")
    implementation("jakarta.inject:jakarta.inject-api")
    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

publishing {
    publications { create<MavenPublication>("mavenJava") { from(components["java"]) } }
    repositories { mavenLocal() }
}

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
    // The CPU backend uses the JDK Vector API in Qwen's tensor-backed
    // subsampler tests. Gradle test workers need the incubator module resolved.
    jvmArgs("--add-modules=jdk.incubator.vector")
}
