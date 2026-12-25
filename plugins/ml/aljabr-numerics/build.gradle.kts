plugins {
    `java-library`
    `java-test-fixtures`
}

dependencies {
    testFixturesApi(platform("org.junit:junit-bom:5.10.2"))
    testFixturesApi("org.junit.jupiter:junit-jupiter-api")
    testImplementation("org.junit.jupiter:junit-jupiter")
}

tasks.test {
    useJUnitPlatform()
}
