plugins {
    `java-library`
}

dependencies {
    api(project(":engine:svg:aljabr-svg"))
    implementation("com.github.weisj:jsvg:2.2.0")
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.test {
    useJUnitPlatform()
}
