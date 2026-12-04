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
    withSourcesJar()
    withJavadocJar()
}

dependencies {
    api(project(":models:diffusion:aljabr-diffusion-execution-api"))
<<<<<<< HEAD
=======
    api(project(":models:diffusion:aljabr-diffusion-execution-loop"))
    api(project(":models:diffusion:aljabr-diffusion-scheduler-euler"))
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.10.2")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher:1.10.2")
}

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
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
