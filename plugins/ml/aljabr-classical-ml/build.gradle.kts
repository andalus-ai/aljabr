plugins {
    `java-library`
}

dependencies {
    api(project(":plugins:ml:aljabr-linear-algebra"))
    api(project(":engine:data:aljabr-dataframe"))
    testImplementation("org.junit.jupiter:junit-jupiter")
}

tasks.test {
    useJUnitPlatform()
}
