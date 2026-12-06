plugins {
<<<<<<< HEAD
    java
}

dependencies {
    implementation(project(":plugins:ml:aljabr-numerics"))
=======
    `java-library`
}

dependencies {
    // Tolerance is part of the public decomposition API. Export Numerics so
    // consumers of the linear-algebra artifact can compile against those
    // public signatures without declaring an otherwise hidden dependency.
    api(project(":plugins:ml:aljabr-numerics"))
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    testImplementation("org.junit.jupiter:junit-jupiter")
}

val jmh by sourceSets.creating {
    java.srcDir("src/jmh/java")
    compileClasspath += sourceSets.main.get().output
    runtimeClasspath += output + compileClasspath
}

configurations[jmh.implementationConfigurationName]
    .extendsFrom(configurations.implementation.get())
configurations[jmh.runtimeOnlyConfigurationName]
    .extendsFrom(configurations.runtimeOnly.get())

dependencies {
    add(jmh.implementationConfigurationName, "org.openjdk.jmh:jmh-core:1.37")
    add(jmh.annotationProcessorConfigurationName, "org.openjdk.jmh:jmh-generator-annprocess:1.37")
}

tasks.register<JavaExec>("jmh") {
    group = "benchmark"
    description = "Runs dense QR and SVD factorization benchmarks."
    dependsOn(jmh.classesTaskName)
    classpath = jmh.runtimeClasspath
    mainClass.set("org.openjdk.jmh.Main")
    args("-f", "1", "-wi", "3", "-i", "5", "-w", "1s", "-r", "1s")

    // Optional selectors keep the default benchmark suite reproducible while
    // allowing focused SVD runs and allocation profiling without editing the
    // build script.
    providers.gradleProperty("jmh.include").orNull?.let { args(it) }
    providers.gradleProperty("jmh.prof").orNull?.let {
        args("-prof", it)
    }
    providers.gradleProperty("jmh.params").orNull
        ?.split(",")
        ?.map(String::trim)
        ?.filter(String::isNotEmpty)
        ?.forEach { args("-p", it) }
    providers.gradleProperty("jmh.result").orNull?.let {
        args("-rf", it)
    }
    providers.gradleProperty("jmh.output").orNull?.let {
        args("-rff", it)
    }
}

tasks.test { useJUnitPlatform() }
