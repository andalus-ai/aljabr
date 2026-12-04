plugins {
<<<<<<< HEAD
    java
}

dependencies {
    implementation(project(":plugins:ml:aljabr-tensor"))
=======
    `java-library`
}

dependencies {
    api(project(":plugins:ml:aljabr-tensor"))
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
}
