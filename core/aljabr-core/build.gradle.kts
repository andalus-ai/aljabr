plugins {
    `java-library`
<<<<<<< HEAD
=======
    `java-test-fixtures`
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
}

group = "tech.kayys.aljabr"
version = "0.1.0-SNAPSHOT"

java { withSourcesJar() }

dependencies {
<<<<<<< HEAD
    api(project(":plugins:ml:aljabr-tensor"))
    api(project(":spi:aljabr-spi-model"))
    testImplementation(platform("org.junit:junit-bom:5.10.0"))
    testImplementation("org.junit.jupiter:junit-jupiter")
=======
    api(project(":spi:aljabr-spi-model"))
    api(project(":spi:aljabr-spi-inference"))
    testImplementation(project(":plugins:ml:aljabr-tensor"))
    testImplementation(platform("org.junit:junit-bom:5.10.0"))
    testImplementation("org.junit.jupiter:junit-jupiter")

    testFixturesApi(platform("org.junit:junit-bom:5.10.0"))
    testFixturesApi("org.junit.jupiter:junit-jupiter-api")
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
}

tasks.test { useJUnitPlatform() }
