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
<<<<<<< HEAD
    implementation(project(":spi:aljabr-spi-model"))
=======
    api(project(":spi:aljabr-spi-model"))
    api(project(":plugins:ml:aljabr-nn"))
    api(project(":plugins:ml:aljabr-tensor"))
    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
    testImplementation(group = "org.junit.jupiter", name = "junit-jupiter")
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    implementation(group = "jakarta.enterprise", name = "jakarta.enterprise.cdi-api")
    implementation(group = "jakarta.inject", name = "jakarta.inject-api")
}

<<<<<<< HEAD
=======
tasks.withType<Test>().configureEach {
    useJUnitPlatform()
    jvmArgs("--add-modules=jdk.incubator.vector")
}

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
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
