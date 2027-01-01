plugins {
    `java-library`
    `maven-publish`
}

dependencies {
    implementation(project(":plugins:ml:aljabr-numerics"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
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
    description = "Runs DataFrame grouped aggregation benchmarks."
    dependsOn(jmh.classesTaskName)
    classpath = jmh.runtimeClasspath
    mainClass.set("org.openjdk.jmh.Main")
    args("-f", "1", "-wi", "3", "-i", "5", "-w", "1s", "-r", "1s")
    providers.gradleProperty("jmh.include").orNull?.let { args(it) }
    providers.gradleProperty("jmh.prof").orNull?.let { args("-prof", it) }
    providers.gradleProperty("jmh.params").orNull
        ?.split(",")
        ?.map(String::trim)
        ?.filter(String::isNotEmpty)
        ?.forEach { args("-p", it) }
    providers.gradleProperty("jmh.result").orNull?.let { args("-rf", it) }
    providers.gradleProperty("jmh.output").orNull?.let { args("-rff", it) }
}

tasks.named("check") {
    dependsOn(jmh.classesTaskName)
}
