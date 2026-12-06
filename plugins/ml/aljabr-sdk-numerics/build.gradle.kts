plugins {
    `java-library`
}

dependencies {
    api(project(":plugins:ml:aljabr-sdk"))
    api(project(":plugins:ml:aljabr-numerics"))
    testImplementation("org.junit.jupiter:junit-jupiter")
}

tasks.test {
    useJUnitPlatform()
}
