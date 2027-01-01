plugins {
    `java-library`
    `java-test-fixtures`
}

group = "tech.kayys.aljabr"
java { withSourcesJar() }

dependencies {
    api(project(":spi:aljabr-spi-model"))
    api(project(":spi:aljabr-spi-inference"))
    implementation(project(":plugins:ml:aljabr-numerics"))
    testImplementation(project(":plugins:ml:aljabr-tensor"))
    testImplementation(platform("org.junit:junit-bom:5.10.0"))
    testImplementation("org.junit.jupiter:junit-jupiter")

    testFixturesApi(platform("org.junit:junit-bom:5.10.0"))
    testFixturesApi("org.junit.jupiter:junit-jupiter-api")
}

tasks.test { useJUnitPlatform() }
