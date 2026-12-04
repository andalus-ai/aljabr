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
    api(project(":core:aljabr-core"))
    api(project(":spi:aljabr-spi-model"))
<<<<<<< HEAD
=======
    api(project(":spi:aljabr-spi-inference"))
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    api(project(":models:aljabr-model-gemma3"))
    implementation(project(":spi:aljabr-spi-tokenizer"))
    api(project(":engine:safetensor:aljabr-safetensor-loader"))
    implementation("com.fasterxml.jackson.core:jackson-databind:2.16.1")
    implementation("jakarta.enterprise:jakarta.enterprise.cdi-api")
    implementation("jakarta.inject:jakarta.inject-api")

    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher:1.10.2")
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
