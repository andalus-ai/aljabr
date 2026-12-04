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

repositories {
    mavenCentral()
    mavenLocal()
}

dependencies {
    api(project(":plugins:ml:aljabr-nn"))
    api(project(":plugins:ml:aljabr-tensor"))
    api(project(":models:diffusion:aljabr-diffusion-scheduler-ddim"))
<<<<<<< HEAD
=======
    api(project(":models:diffusion:aljabr-diffusion-execution-loop"))
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
    testImplementation(group = "org.junit.jupiter", name = "junit-jupiter")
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

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
}
