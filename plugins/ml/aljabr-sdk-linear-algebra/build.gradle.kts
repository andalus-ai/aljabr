plugins {
    `java-library`
}

dependencies {
    api(project(":plugins:ml:aljabr-sdk"))
    api(project(":plugins:ml:aljabr-linear-algebra"))
    testImplementation("org.junit.jupiter:junit-jupiter")
}

tasks.test {
    useJUnitPlatform()
}
