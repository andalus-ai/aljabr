plugins {
    `java-library`
}

group = "tech.kayys.aljabr"
java { withSourcesJar() }

dependencies {
    api(project(":core:aljabr-core"))
    api(project(":plugins:ml:aljabr-tensor"))
    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
    testImplementation(platform("org.junit:junit-bom:5.10.0"))
    testImplementation("org.junit.jupiter:junit-jupiter")
}

tasks.test { useJUnitPlatform() }
