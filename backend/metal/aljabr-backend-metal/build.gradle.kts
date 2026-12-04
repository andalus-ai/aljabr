plugins {
    `java-library`
    `maven-publish`
}

group = "tech.kayys.aljabr"
version = "0.1.0-SNAPSHOT"

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(25))
    }
}
sourceSets {
    main {
        java {
            setSrcDirs(listOf("src/main/java"))
            include("tech/kayys/aljabr/backend/metal/binding/MetalBinding.java")
            include("tech/kayys/aljabr/backend/metal/binding/MetalCpuFallback.java")
            include("tech/kayys/aljabr/backend/metal/binding/MetalFlashAttentionBinding.java")
            include("tech/kayys/aljabr/backend/metal/binding/MetalFlashAttentionCpuFallback.java")
            include("tech/kayys/aljabr/backend/metal/binding/MetalLibraryDiscovery.java")
            include("tech/kayys/aljabr/backend/metal/MetalComputeBackend.java")
            include("tech/kayys/aljabr/backend/metal/MetalTensorStorageAccess.java")
            include("tech/kayys/aljabr/backend/metal/MetalComputeProvider.java")
            include("tech/kayys/aljabr/backend/metal/MetalRuntimePolicy.java")
            include("tech/kayys/aljabr/backend/metal/MetalFallbackPolicy.java")
            include("tech/kayys/aljabr/backend/metal/MetalExecutionEvent.java")
            include("tech/kayys/aljabr/backend/metal/MetalExecutionObserver.java")
<<<<<<< HEAD
=======
            include("tech/kayys/aljabr/backend/metal/cache/MetalKVCacheStorage.java")
            include("tech/kayys/aljabr/backend/metal/cache/MetalKVCacheBufferHandle.java")
            include("tech/kayys/aljabr/backend/metal/cache/MetalKVCacheBufferAccess.java")
            include("tech/kayys/aljabr/backend/metal/cache/MetalNativeKVCacheBufferTransferService.java")
            include("tech/kayys/aljabr/backend/metal/cache/MetalKVCacheTransferCostProfile.java")
            include("tech/kayys/aljabr/backend/metal/cache/MetalKVCacheAttentionConsumer.java")
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        }
        resources {
            // src/main/resources is already part of Gradle's default source set.
            // Add only the generated/native resource directory to avoid copying
            // META-INF/services entries twice.
            srcDir("src/main/cpp/resources")
        }
    }
}


dependencies {
    api(project(":spi:aljabr-spi-compute"))
<<<<<<< HEAD
=======
    api(project(":core:aljabr-core"))
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    implementation(project(":plugins:ml:aljabr-tensor"))
    implementation(project(":backend:cpu:aljabr-backend-cpu"))
    implementation("org.jboss.logging:jboss-logging:3.6.1.Final")
    implementation("jakarta.enterprise:jakarta.enterprise.cdi-api:4.1.0")
    testImplementation("org.junit.jupiter:junit-jupiter")
<<<<<<< HEAD
=======
    testImplementation(testFixtures(project(":core:aljabr-core")))
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

// Show CSV output only for the opt-in native Metal benchmark. Regular test
// runs keep Gradle's default output capture to avoid noisy successful tests.
val metalBenchmarkEnabled = System.getenv("ALJABR_METAL_BENCH")?.let {
    it == "1" || it.equals("true", ignoreCase = true)
} ?: false

// Native dispatch tracing writes to stdout/stderr. Surface those streams for
// diagnostic runs too; otherwise the native triple-batch entry/reject markers
// are captured by Gradle and disappear from the failure output.
val metalDispatchTraceEnabled = System.getenv("ALJABR_METAL_TRACE_BATCH_DISPATCH")?.let {
    it == "1" || it.equals("true", ignoreCase = true)
} ?: false

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
    testLogging {
        // Show detailed assertion messages and the failing source line in CI.
        // This is especially important for native numerical-parity failures,
        // where a test name alone does not identify the bad output or row.
        events("failed")
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
        showExceptions = true
        showCauses = true
        showStackTraces = true
        showStandardStreams = metalBenchmarkEnabled || metalDispatchTraceEnabled
    }
}

publishing {
    publications {
        create<MavenPublication>("mavenJava") {
            from(components["java"])
        }
    }
    repositories {
        mavenLocal()
    }
}