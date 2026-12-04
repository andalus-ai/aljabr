plugins {
    `java-library`
}

dependencies {
    api(project(":core:aljabr-core"))
<<<<<<< HEAD
=======
    api(project(":plugins:ml:aljabr-tensor"))
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
}
