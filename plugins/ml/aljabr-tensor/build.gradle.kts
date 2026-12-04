
plugins {
    `java-library`
<<<<<<< HEAD
}

dependencies {
=======
    `java-test-fixtures`
}

dependencies {
    testFixturesApi(platform("org.junit:junit-bom:5.10.0"))
    testFixturesApi("org.junit.jupiter:junit-jupiter-api")
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    api(project(":core:aljabr-diagnostics"))
    val aljabrCoreProject = findProject(":core:aljabr-core")
    if (aljabrCoreProject != null) {
        testImplementation(aljabrCoreProject)
    }

    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
}
