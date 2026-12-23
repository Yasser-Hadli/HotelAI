---
id: donnees_reservation
title: Lecture des données de réservation
version: 1.0
source: HotelAI, corpus de démonstration
licence: CC BY 4.0
---

> Document fictif de démonstration. Il ne décrit pas les règles officielles d'un hôtel réel ni celles des hôtels du jeu de données Hotel Booking Demand.

## Signification de is_canceled

Dans le jeu de données Hotel Booking Demand, la variable is_canceled vaut 1 lorsque la réservation a été annulée ou s'est terminée en non-présentation, et 0 lorsque le séjour a été honoré. Le modèle de prédiction HotelAI renvoie cette même classe ; ce n'est pas une probabilité.

## Délai de réservation

La variable lead_time indique le nombre de jours entre la date de réservation et la date d'arrivée. Les variables stays_in_weekend_nights et stays_in_week_nights comptent les nuits de week-end et de semaine du séjour.

## Usage de la prédiction

Une prédiction d'annulation est une alerte d'aide à la décision. Elle ne déclenche aucune annulation automatique ; le responsable des réservations peut contacter le client pour confirmer son séjour.
