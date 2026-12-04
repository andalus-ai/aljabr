plugins {
    `java-library`
    `maven-publish`
}
<<<<<<< HEAD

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
    implementation("tech.kayys.aljabr:aljabr-spi-model:0.1.0-SNAPSHOT")
    implementation(group = "jakarta.enterprise", name = "jakarta.enterprise.cdi-api")
    implementation(group = "jakarta.inject", name = "jakarta.inject-api")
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
=======
group = "tech.kayys.aljabr"
version = "0.1.0-SNAPSHOT"
java { toolchain { languageVersion.set(JavaLanguageVersion.of(25)) } }
repositories { mavenCentral(); mavenLocal() }
dependencies {
    api("tech.kayys.aljabr:aljabr-spi-model:0.1.0-SNAPSHOT")
    api(project(":plugins:ml:aljabr-nn"))
    api(project(":models:aljabr-model-embedding-common"))
    implementation(group = "jakarta.enterprise", name = "jakarta.enterprise.cdi-api")
    implementation(group = "jakarta.inject", name = "jakarta.inject-api")
    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
    testImplementation(group = "org.junit.jupiter", name = "junit-jupiter")
    testRuntimeOnly(group = "org.junit.platform", name = "junit-platform-launcher", version = "1.10.2")
}
publishing {
    publications { create<MavenPublication>("mavenJava") { from(components["java"]) } }
    repositories { mavenLocal() }
}
tasks.withType<Test>().configureEach { useJUnitPlatform() }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
