plugins {
    `java-library`
}

group = "tech.kayys.aljabr"
version = "0.1.0-SNAPSHOT"

java { withSourcesJar() }

dependencies {
    api(project(":core:aljabr-core"))
<<<<<<< HEAD
=======
    api(project(":plugins:ml:aljabr-tensor"))
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
    testImplementation(platform("org.junit:junit-bom:5.10.0"))
    testImplementation("org.junit.jupiter:junit-jupiter")
}

tasks.test { useJUnitPlatform() }
