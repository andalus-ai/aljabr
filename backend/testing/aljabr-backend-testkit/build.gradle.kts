plugins {
    `java-test-fixtures`
}

dependencies {
    testFixturesApi(project(":spi:aljabr-spi-compute"))
    testFixturesApi(project(":plugins:ml:aljabr-tensor"))
    testFixturesApi(platform("org.junit:junit-bom:5.10.0"))
    testFixturesApi("org.junit.jupiter:junit-jupiter-api")
}
