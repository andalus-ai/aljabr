plugins {
    `java-library`
}

java {
    toolchain { languageVersion.set(JavaLanguageVersion.of(25)) }
}

dependencies {
    api(project(":spi:aljabr-spi-compute"))
    api(project(":core:aljabr-compute-runtime"))
    api(project(":plugins:ml:aljabr-tensor"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
    testRuntimeOnly(project(":backend:cpu:aljabr-backend-cpu"))
}

tasks.withType<Test>().configureEach { useJUnitPlatform() }
